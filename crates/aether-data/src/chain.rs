//! OpenMC-format depletion chain XML parser.
//!
//! Parses `<depletion_chain>` files with nuclide decay paths, neutron reaction
//! pathways, and fission product yields (the schema used by
//! `chain_endfb80_pwr.xml` and OpenMC's `Chain.from_xml`).

use std::collections::BTreeMap;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::error::{DataError, Result};

/// One radioactive decay branch.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecayBranch {
    /// Decay mode string (`beta-`, `beta+`, `alpha`, `IT`, ...).
    pub decay_type: String,
    /// Daughter nuclide name.
    pub target: String,
    /// Branching ratio relative to all decays of the parent.
    pub branching_ratio: f64,
}

/// One neutron-induced transmutation pathway (reaction without fission).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChainReaction {
    /// Reaction type string, e.g. `(n,gamma)`, `(n,2n)`, `(n,alpha)`, `(n,p)`.
    pub reaction_type: String,
    /// Product nuclide name, if present.
    pub target: Option<String>,
    /// Reaction branching ratio (defaults to 1.0).
    pub branching_ratio: f64,
    /// Q value in eV if provided.
    pub q_ev: Option<f64>,
}

/// Fission yields at a given incident neutron energy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FissionYield {
    /// Incident neutron energy in eV.
    pub energy_ev: f64,
    /// `(product nuclide, yield)` pairs.
    pub products: Vec<(String, f64)>,
}

/// One nuclide node in a depletion chain.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ChainNuclide {
    /// Nuclide name, e.g. `"U235"`.
    pub name: String,
    /// Half-life in seconds (None for stable nuclides).
    pub half_life_s: Option<f64>,
    /// Decay branches.
    pub decays: Vec<DecayBranch>,
    /// Neutron reaction paths (excluding fission, which is implicit).
    pub reactions: Vec<ChainReaction>,
    /// Energy-dependent fission product yields.
    pub fission_yields: Vec<FissionYield>,
}

/// Complete depletion chain keyed by nuclide name.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DepletionChain {
    /// Nuclides in the chain.
    pub nuclides: BTreeMap<String, ChainNuclide>,
}

impl ChainNuclide {
    /// Decay constant `ln(2)/T_half` in 1/s (0 for stable nuclides).
    #[must_use]
    pub fn decay_constant(&self) -> f64 {
        self.half_life_s
            .filter(|&t| t > 0.0 && t.is_finite())
            .map_or(0.0, |t| std::f64::consts::LN_2 / t)
    }

    /// Interpolated fission yield for `product` at incident energy `energy_ev`.
    /// Falls back to thermal (lowest energy) yields when exact energy absent.
    #[must_use]
    pub fn fission_yield(&self, product: &str, energy_ev: f64) -> Option<f64> {
        if self.fission_yields.is_empty() {
            return None;
        }
        let mut sorted = self.fission_yields.clone();
        sorted.sort_by(|a, b| a.energy_ev.total_cmp(&b.energy_ev));
        let lookup = |y: &FissionYield| {
            y.products
                .iter()
                .find(|(name, _)| name == product)
                .map(|(_, v)| *v)
        };
        if energy_ev <= sorted[0].energy_ev {
            return lookup(&sorted[0]);
        }
        let last = sorted.len() - 1;
        if energy_ev >= sorted[last].energy_ev {
            return lookup(&sorted[last]);
        }
        let upper = sorted.partition_point(|y| y.energy_ev <= energy_ev);
        let hi = upper.min(last);
        let lo = hi - 1;
        let y0 = lookup(&sorted[lo]);
        let y1 = lookup(&sorted[hi]);
        match (y0, y1) {
            (Some(a), Some(b)) => {
                let de = sorted[hi].energy_ev - sorted[lo].energy_ev;
                let t = if de > 1e-30 {
                    (energy_ev - sorted[lo].energy_ev) / de
                } else {
                    0.0
                };
                Some(a + t * (b - a))
            }
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }
}

impl DepletionChain {
    /// Parse a depletion chain XML document.
    ///
    /// # Errors
    ///
    /// Returns [`DataError::InvalidInput`] for malformed XML or missing nuclide names.
    pub fn from_xml(xml: &str) -> Result<Self> {
        let mut nuclides = BTreeMap::new();
        for block in find_blocks(xml, "nuclide") {
            let attrs = parse_attributes(block.open_tag)?;
            let name = attrs
                .get("name")
                .ok_or_else(|| {
                    DataError::InvalidInput("nuclide element missing `name` attribute".to_string())
                })?
                .clone();
            let half_life_s = match attrs.get("half_life") {
                Some(text) => Some(parse_f64(text, "half_life")?),
                None => None,
            };
            let mut node = ChainNuclide {
                name: name.clone(),
                half_life_s,
                ..ChainNuclide::default()
            };
            for decay in find_empty_tags(block.body, "decay") {
                let attrs = parse_attributes(decay)?;
                let target = attrs.get("target").cloned().ok_or_else(|| {
                    DataError::InvalidInput(format!("decay in `{name}` missing target"))
                })?;
                let decay_type = attrs
                    .get("type")
                    .cloned()
                    .unwrap_or_else(|| "decay".to_string());
                let branching_ratio = attrs
                    .get("branching_ratio")
                    .map_or(Ok(1.0), |v| parse_f64(v, "branching_ratio"))?;
                node.decays.push(DecayBranch {
                    decay_type,
                    target,
                    branching_ratio,
                });
            }
            for reaction in find_empty_tags(block.body, "reaction") {
                let attrs = parse_attributes(reaction)?;
                let reaction_type = attrs
                    .get("type")
                    .cloned()
                    .unwrap_or_else(|| "(n,gamma)".to_string());
                let target = attrs.get("target").cloned();
                let branching_ratio = attrs
                    .get("branching_ratio")
                    .map_or(Ok(1.0), |v| parse_f64(v, "branching_ratio"))?;
                let q_ev = match attrs.get("Q") {
                    Some(v) => Some(parse_f64(v, "Q")?),
                    None => None,
                };
                node.reactions.push(ChainReaction {
                    reaction_type,
                    target,
                    branching_ratio,
                    q_ev,
                });
            }
            for yield_block in find_blocks(block.body, "fission_yields") {
                let attrs = parse_attributes(yield_block.open_tag)?;
                let energy_ev = attrs
                    .get("energy")
                    .map_or(Ok(0.0253), |v| parse_f64(v, "energy"))?;
                let products_text =
                    extract_element_text(yield_block.body, "products").unwrap_or_default();
                let data_text = extract_element_text(yield_block.body, "data").unwrap_or_default();
                let names: Vec<&str> = products_text.split_whitespace().collect();
                let values: Vec<f64> = data_text
                    .split_whitespace()
                    .map(|s| parse_f64(s, "fission yield"))
                    .collect::<Result<Vec<_>>>()?;
                if names.len() != values.len() {
                    return Err(DataError::InvalidInput(format!(
                        "fission yield product/data mismatch in `{name}`"
                    )));
                }
                let products = names
                    .into_iter()
                    .zip(values)
                    .map(|(n, v)| (n.to_string(), v))
                    .collect();
                node.fission_yields.push(FissionYield {
                    energy_ev,
                    products,
                });
            }
            nuclides.insert(name, node);
        }
        if nuclides.is_empty() {
            return Err(DataError::InvalidInput(
                "depletion chain XML contains no nuclide elements".to_string(),
            ));
        }
        Ok(Self { nuclides })
    }

    /// Load and parse a depletion chain XML file.
    ///
    /// # Errors
    ///
    /// Returns [`DataError::Io`] or [`DataError::InvalidInput`].
    pub fn from_file(path: &Path) -> Result<Self> {
        let xml = std::fs::read_to_string(path).map_err(|source| DataError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_xml(&xml)
    }

    /// Borrow a nuclide by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&ChainNuclide> {
        self.nuclides.get(name)
    }

    /// Number of nuclides in the chain.
    #[must_use]
    pub fn len(&self) -> usize {
        self.nuclides.len()
    }

    /// Returns `true` when the chain has no nuclides.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nuclides.is_empty()
    }
}

fn parse_f64(text: &str, field: &str) -> Result<f64> {
    text.trim().parse::<f64>().map_err(|_| {
        DataError::InvalidInput(format!("invalid floating point value `{text}` for {field}"))
    })
}

struct Block<'a> {
    open_tag: &'a str,
    body: &'a str,
}

fn find_blocks<'a>(xml: &'a str, tag: &str) -> Vec<Block<'a>> {
    let open_pattern = format!("<{tag}");
    let close_pattern = format!("</{tag}>");
    let mut blocks = Vec::new();
    let mut cursor = 0;
    while let Some(rel_start) = xml[cursor..].find(&open_pattern) {
        let start = cursor + rel_start;
        let after = start + open_pattern.len();
        let next_byte = xml[after..].chars().next();
        if next_byte.is_some_and(|c| !c.is_whitespace() && c != '>' && c != '/') {
            cursor = after;
            continue;
        }
        let Some(tag_end_rel) = xml[start..].find('>') else {
            break;
        };
        let tag_end = start + tag_end_rel;
        let open_tag = &xml[start + 1..tag_end];
        let self_closing = xml[start..=tag_end].ends_with("/>");
        if self_closing {
            blocks.push(Block { open_tag, body: "" });
            cursor = tag_end + 1;
            continue;
        }
        let body_start = tag_end + 1;
        let Some(close_rel) = xml[body_start..].find(&close_pattern) else {
            break;
        };
        let body_end = body_start + close_rel;
        blocks.push(Block {
            open_tag,
            body: &xml[body_start..body_end],
        });
        cursor = body_end + close_pattern.len();
    }
    blocks
}

fn find_empty_tags<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let pattern = format!("<{tag}");
    let mut tags = Vec::new();
    let mut cursor = 0;
    while let Some(rel) = xml[cursor..].find(&pattern) {
        let start = cursor + rel;
        let after = start + pattern.len();
        if xml[after..]
            .chars()
            .next()
            .is_some_and(|c| !c.is_whitespace() && c != '>' && c != '/')
        {
            cursor = after;
            continue;
        }
        let Some(end_rel) = xml[start..].find('>') else {
            break;
        };
        let end = start + end_rel;
        tags.push(&xml[start + 1..end]);
        cursor = end + 1;
    }
    tags
}

fn extract_element_text(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let start = xml.find(&open)? + open.len();
    let end = xml[start..].find(&close)? + start;
    Some(xml[start..end].trim().to_string())
}

fn parse_attributes(text: &str) -> Result<BTreeMap<String, String>> {
    let trimmed = text.trim().trim_end_matches('/').trim();
    let mut attrs = BTreeMap::new();
    let mut pos = 0;
    let chars: Vec<char> = trimmed.chars().collect();
    while pos < chars.len() {
        while pos < chars.len() && (chars[pos].is_whitespace() || chars[pos] == '/') {
            pos += 1;
        }
        if pos >= chars.len() {
            break;
        }
        // Skip element name on open tags.
        if attrs.is_empty() && pos == 0 && chars[pos] != '"' {
            let mut probe = pos;
            while probe < chars.len() && !chars[probe].is_whitespace() {
                probe += 1;
            }
            if probe < chars.len() {
                let first_token: String = chars[pos..probe].iter().collect();
                if !first_token.contains('=') {
                    pos = probe;
                    continue;
                }
            }
        }
        let key_start = pos;
        while pos < chars.len() && chars[pos] != '=' && !chars[pos].is_whitespace() {
            pos += 1;
        }
        let key: String = chars[key_start..pos].iter().collect();
        while pos < chars.len() && chars[pos].is_whitespace() {
            pos += 1;
        }
        if pos >= chars.len() || chars[pos] != '=' {
            if key.is_empty() {
                break;
            }
            return Err(DataError::InvalidInput(format!(
                "malformed attribute `{key}` in <{trimmed}>"
            )));
        }
        pos += 1;
        while pos < chars.len() && chars[pos].is_whitespace() {
            pos += 1;
        }
        let quote = *chars
            .get(pos)
            .ok_or_else(|| DataError::InvalidInput(format!("unterminated attribute `{key}`")))?;
        if quote != '"' && quote != '\'' {
            return Err(DataError::InvalidInput(format!(
                "attribute `{key}` value must be quoted"
            )));
        }
        pos += 1;
        let val_start = pos;
        while pos < chars.len() && chars[pos] != quote {
            pos += 1;
        }
        if pos >= chars.len() {
            return Err(DataError::InvalidInput(format!(
                "unterminated attribute `{key}`"
            )));
        }
        let value: String = chars[val_start..pos].iter().collect();
        attrs.insert(key, value);
        pos += 1;
    }
    Ok(attrs)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
<depletion_chain>
  <nuclide name="I135" half_life="23652.0" decay_modes="1">
    <decay type="beta-" target="Xe135" branching_ratio="1.0"/>
  </nuclide>
  <nuclide name="Xe135" half_life="32904.0" decay_modes="1" reactions="1">
    <decay type="beta-" target="Xe136" branching_ratio="1.0"/>
    <reaction type="(n,gamma)" target="Xe136" branching_ratio="1.0"/>
  </nuclide>
  <nuclide name="Xe136" reactions="0"/>
  <nuclide name="U235" half_life="2.3484e9" reactions="0">
    <neutron_fission_yields>
      <energies>0.0253 500000.0</energies>
      <fission_yields energy="0.0253">
        <products>I135 Xe135</products>
        <data>0.0639 0.003</data>
      </fission_yields>
      <fission_yields energy="500000.0">
        <products>I135 Xe135</products>
        <data>0.0660 0.004</data>
      </fission_yields>
    </neutron_fission_yields>
  </nuclide>
</depletion_chain>
"#;

    #[test]
    fn parses_chain_and_decay_constants() {
        let chain = DepletionChain::from_xml(SAMPLE).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(chain.len(), 4);
        let i135 = chain.get("I135").unwrap_or_else(|| panic!("I135"));
        assert!((i135.decay_constant() - std::f64::consts::LN_2 / 23652.0).abs() < 1e-15);
        assert_eq!(i135.decays.len(), 1);
        assert_eq!(i135.decays[0].target, "Xe135");
        let xe135 = chain.get("Xe135").unwrap_or_else(|| panic!("Xe135"));
        assert_eq!(xe135.reactions.len(), 1);
        assert_eq!(xe135.reactions[0].reaction_type, "(n,gamma)");
        let xe136 = chain.get("Xe136").unwrap_or_else(|| panic!("Xe136"));
        assert_eq!(xe136.decay_constant(), 0.0);
    }

    #[test]
    fn parses_and_interpolates_fission_yields() {
        let chain = DepletionChain::from_xml(SAMPLE).unwrap_or_else(|e| panic!("{e}"));
        let u235 = chain.get("U235").unwrap_or_else(|| panic!("U235"));
        let y_thermal = u235.fission_yield("I135", 0.0253).unwrap_or(0.0);
        let y_mid = u235.fission_yield("I135", 250_000.0).unwrap_or(0.0);
        let y_fast = u235.fission_yield("I135", 1.0e6).unwrap_or(0.0);
        assert!((y_thermal - 0.0639).abs() < 1e-12);
        assert!((y_fast - 0.0660).abs() < 1e-12);
        assert!((y_mid - 0.06495).abs() < 1e-9);
        assert!(u235.fission_yield("Missing", 0.0253).is_none());
    }

    #[test]
    fn rejects_malformed_xml() {
        assert!(DepletionChain::from_xml("<depletion_chain></depletion_chain>").is_err());
        let malformed = SAMPLE.replace("name=\"I135\"", "");
        assert!(DepletionChain::from_xml(&malformed).is_err());
    }
}

//! Native SPLINTHER GUI binary.

#![allow(clippy::doc_markdown)]

use std::path::PathBuf;

fn main() -> eframe::Result<()> {
    let path = std::env::args().nth(1).map(PathBuf::from);
    splinther_gui::run_gui(path)
}

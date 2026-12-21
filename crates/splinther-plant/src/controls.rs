//! PID load-following controller with anti-windup.

/// Discrete PID controller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PidController {
    /// Proportional gain.
    pub kp: f64,
    /// Integral gain.
    pub ki: f64,
    /// Derivative gain.
    pub kd: f64,
    /// Output lower bound.
    pub out_min: f64,
    /// Output upper bound.
    pub out_max: f64,
    integral: f64,
    previous_error: f64,
}

impl PidController {
    /// Construct a PID controller with initial zero state.
    #[must_use]
    pub fn new(kp: f64, ki: f64, kd: f64, out_min: f64, out_max: f64) -> Self {
        Self {
            kp,
            ki,
            kd,
            out_min,
            out_max,
            integral: 0.0,
            previous_error: 0.0,
        }
    }

    /// Update with setpoint/measurement over `dt_s`, returning clamped output.
    pub fn update(&mut self, setpoint: f64, measurement: f64, dt_s: f64) -> f64 {
        let error = setpoint - measurement;
        let derivative = if dt_s > 0.0 {
            (error - self.previous_error) / dt_s
        } else {
            0.0
        };
        let raw = self.kp * error + self.integral + self.kd * derivative;
        let output = raw.clamp(self.out_min, self.out_max);
        // Conditional integration anti-windup only when not saturated.
        if (raw - output).abs() < 1e-12 && dt_s > 0.0 {
            self.integral =
                (self.integral + self.ki * error * dt_s).clamp(self.out_min, self.out_max);
        }
        self.previous_error = error;
        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pid_regulates_first_order_process_without_windup() {
        let mut pid = PidController::new(2.0, 0.5, 0.05, 0.0, 2.0);
        let mut x = 0.0;
        let dt = 0.05;
        for _ in 0..400 {
            let u = pid.update(1.0, x, dt);
            x += dt * (u - x);
        }
        assert!((x - 1.0).abs() < 0.02, "x={x}");
        assert!(pid.integral.abs() <= 2.0);
    }
}

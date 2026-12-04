//! Directed scalar-f64 rounding used by conservative numeric bounds.

/// Adds two values and rounds the result upward.
pub(super) fn add_up(left: f64, right: f64) -> f64 {
    if left == 0.0 || right == 0.0 {
        left + right
    } else {
        (left + right).next_up()
    }
}

/// Adds two values and rounds the result downward.
pub(super) fn add_down(left: f64, right: f64) -> f64 {
    if left == 0.0 || right == 0.0 {
        left + right
    } else {
        (left + right).next_down()
    }
}

/// Multiplies two values and rounds the result upward.
pub(super) fn multiply_up(left: f64, right: f64) -> f64 {
    if left == 0.0 || right == 0.0 {
        left * right
    } else {
        (left * right).next_up()
    }
}

/// Multiplies two values and rounds the result downward.
pub(super) fn multiply_down(left: f64, right: f64) -> f64 {
    if left == 0.0 || right == 0.0 {
        left * right
    } else {
        (left * right).next_down()
    }
}

/// Takes a nonnegative square root and rounds the result upward.
pub(super) fn sqrt_up(value: f64) -> f64 {
    if value == 0.0 {
        0.0
    } else {
        value.sqrt().next_up()
    }
}

theorem add_zero_left (n : Nat) : 0 + n = n := by
  induction n with
  | zero => rfl
  | succ k ih => rw [Nat.add_succ, ih]

theorem double_eq_add (n : Nat) : 2 * n = n + n := by
  omega

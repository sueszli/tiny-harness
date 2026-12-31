inductive Sign
  | neg
  | zero
  | pos

structure Pair where
  fst : Nat
  snd : Nat

abbrev Score := Nat

def doubleNat (n : Nat) : Nat := n + n

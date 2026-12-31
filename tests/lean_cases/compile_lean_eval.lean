def fact : Nat → Nat
  | 0 => 1
  | n + 1 => (n + 1) * fact n

#eval fact 5
#eval [1, 2, 3].map (· * 2)

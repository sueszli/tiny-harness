import Velvet

method choose (flag : Bool) (a b : Int) returns (r : Int)
  ensures flag = true → r = a
  ensures flag = false → r = b
do
  if flag then
    return a
  else
    return b

prove_correct choose by
  velvet_vcgen [choose] with finish

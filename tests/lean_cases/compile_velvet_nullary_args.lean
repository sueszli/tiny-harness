import Velvet

method answer returns (r : Int)
  ensures r = 42
do
  return 42

prove_correct answer by
  velvet_vcgen [answer] with finish

def clampIndex (i n : Nat) : Nat :=
  if i < n then i else 0

def wrapIndex (i n : Nat) : Nat :=
  i % n

theorem clamp_index_in_bounds (i n : Nat) (hn : 0 < n) :
    clampIndex i n < n := by
  unfold clampIndex
  split
  · rename_i h
    exact h
  · exact hn

theorem wrap_index_in_bounds (i n : Nat) (hn : 0 < n) :
    wrapIndex i n < n := by
  unfold wrapIndex
  exact Nat.mod_lt i hn

theorem clamp_index_zero_when_empty (i : Nat) : clampIndex i 0 = 0 := by
  unfold clampIndex
  exact if_neg (Nat.not_lt_zero i)

#print axioms clamp_index_in_bounds
#print axioms wrap_index_in_bounds
#print axioms clamp_index_zero_when_empty

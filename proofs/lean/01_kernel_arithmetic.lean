theorem kernel_zero_add (n : Nat) : 0 + n = n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [Nat.add_succ, ih]

theorem kernel_add_comm (a b : Nat) : a + b = b + a := by
  induction b with
  | zero => simp
  | succ b ih =>
      rw [Nat.add_succ, ih]
      exact (Nat.succ_add b a).symm

theorem kernel_add_assoc (a b c : Nat) : (a + b) + c = a + (b + c) := by
  induction c with
  | zero => rfl
  | succ c ih =>
      rw [Nat.add_succ, Nat.add_succ, Nat.add_succ, ih]

#print axioms kernel_zero_add
#print axioms kernel_add_comm
#print axioms kernel_add_assoc

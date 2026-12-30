inductive Bit where
  | zero
  | one
  deriving DecidableEq

open Bit

def bitXor : Bit → Bit → Bit
  | zero, zero => zero
  | zero, one => one
  | one, zero => one
  | one, one => zero

theorem bitxor_comm (a b : Bit) : bitXor a b = bitXor b a := by
  cases a <;> cases b <;> rfl

theorem bitxor_self (a : Bit) : bitXor a a = zero := by
  cases a <;> rfl

theorem bitxor_zero (a : Bit) : bitXor a zero = a := by
  cases a <;> rfl

theorem bitxor_assoc (a b c : Bit) :
    bitXor (bitXor a b) c = bitXor a (bitXor b c) := by
  cases a <;> cases b <;> cases c <;> rfl

#print axioms bitxor_comm
#print axioms bitxor_self
#print axioms bitxor_zero
#print axioms bitxor_assoc

-- negative control: deliberate stale edit

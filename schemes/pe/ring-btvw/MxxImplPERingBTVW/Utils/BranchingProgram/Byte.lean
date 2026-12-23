import MxxPEPrimitive.PECore.Experiment

/-! Encoding and decoding an eight-bit symbol in most-significant-bit order. -/
namespace AdvancedEncryption.PE.BranchingProgram

/-- An 8-bit symbol. -/
abbrev Sym := Fin 256

/-- The 8 bits of a symbol, most significant first. -/
def symBits (s : Sym) : List Bool := List.ofFn fun i : Fin 8 => s.val.testBit (7 - i.val)

/-- Bits read as a number, most significant first. -/
def ofBits (l : List Bool) : ℕ := l.foldl (fun acc b => 2 * acc + b.toNat) 0

theorem ofBits_symBits : ∀ s : Sym, ofBits (symBits s) = s.val := by decide +kernel

theorem length_symBits (s : Sym) : (symBits s).length = 8 := by simp [symBits]

theorem symBits_injective : Function.Injective symBits := fun s t h =>
  Fin.ext (by rw [← ofBits_symBits s, ← ofBits_symBits t, h])

theorem flatMap_symBits_injective :
    ∀ {l l' : List Sym}, l.flatMap symBits = l'.flatMap symBits → l = l'
  | [], [], _ => rfl
  | [], s :: l', h => by
    have := congrArg List.length h
    simp [length_symBits] at this; omega
  | s :: l, [], h => by
    have := congrArg List.length h
    simp [length_symBits] at this
  | s :: l, s' :: l', h => by
    simp only [List.flatMap_cons] at h
    obtain ⟨h1, h2⟩ := List.append_inj h (by rw [length_symBits, length_symBits])
    rw [symBits_injective h1, flatMap_symBits_injective h2]

end AdvancedEncryption.PE.BranchingProgram

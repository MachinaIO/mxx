import MxxStd.Examples.RegevPKE.Games

/-!
# The interactive experiment used by the reduction

Only the seed and the noisy product enter the public key. The matrix from the
LWE instance is the reply at the seed. Every other hash input has its own
lazily sampled matrix. A malformed pair does not spend the challenge.
-/

namespace SigabaNeo.Examples.RegevPKE
open SigabaNeo.Lattices Cslib Cslib.Probability Matrix
open SigabaNeo.DSL SigabaNeo.Foundations
open ROM
noncomputable section
namespace CPA

/-- Instances with a more expensive adversary already pay the full target. -/
def budget (κ : ℕ) : ℕ := 2^κ

abbrev Query := Fin 5 × Bits
abbrev Responder (σ : Type) := Query → StateT σ PMF Bits
abbrev Program (α : Type) := ProbOracleComp (fun _ : Query ↦ Bits) α

structure Session (κ : ℕ) where
  cache : History κ := []
  spent : Bool := false

variable {κ : ℕ}

def choose (b : Bool) (xy : Bool × Bool) := if b then xy.2 else xy.1
def pk (ρ : Seed κ) (p : Pair κ) := publicKey (List.ofFn ρ) p.2

def hash (ρ : Seed κ) (A : ArrayA κ) (x : Bits) (s : Session κ) : PMF (Bits × Session κ) :=
  if x = List.ofFn ρ then PMF.pure (matrix A,s)
  else match s.cache.lookup x with
    | some B => PMF.pure (matrix B,s)
    | none => (unif (ArrayA κ)).map fun B ↦ (matrix B,{s with cache := (x,B)::s.cache})

/-- The experiment takes a distribution of unshifted ciphertexts.
Channel 0 has no pending receive. Channel 2 is private. -/
def respond (ρ : Seed κ) (p : Pair κ) (b : Bool) (D : PMF (CT κ)) : Responder (Session κ) :=
  fun q s ↦ match q.1.val with
  | 1 => hash ρ p.1 q.2 s
  | 3 => PMF.pure (pk ρ p,s)
  | 4 => match (fromBits q.2 : Option (Bool × Bool)) with
    | none => PMF.pure ([],s)
    | some v =>
      if s.spent then PMF.pure ([],s)
      else D.map fun c ↦ (ciphertext (shift (choose b v) c), {s with spent := true})
  | _ => PMF.pure ([],s)

def masks (p : Pair κ) : PMF (CT κ) :=
  (unif (Coins (rows κ))).map (mask p)

def interaction (M : Machine 5) (b : Bool) (ρ : Seed κ) (p : Pair κ)
    (D : PMF (CT κ)) : PMF Bits :=
  (M.runWith (respond ρ p b D) (input κ) {}).map Prod.fst

def simulate (M : Machine 5) (b : Bool) (p : Pair κ) : PMF Bits :=
  (unif (Seed κ)).bind fun ρ ↦ interaction M b ρ p (masks p)

def genuine (κ : ℕ) : PMF (Pair κ) := samples (rows κ) (dim κ) (width κ) (noise κ)
def randomKey (κ : ℕ) : PMF (Pair κ) := unif (Pair κ)

def accepts (w : Bits) : Bool := w == [true]

/-- Compress an external history to the first reply per non-seed query.
Fresh replies go at the front, as in the handler's state tape. -/
def store (seed : Bits) (t : History κ) (e : Bits × ArrayA κ) : History κ :=
  if e.1 = seed then t
  else match t.lookup e.1 with
    | some _ => t
    | none => e::t

def book (seed : Bits) (h : History κ) := h.foldl (store seed) []

theorem book_add (seed : Bits) (h : History κ) (x : Bits) (A : ArrayA κ) :
    book seed (h ++ [(x,A)]) = store seed (book seed h) (x,A) := by
  simp [book]

theorem book_lookup (seed : Bits) (h : History κ) (x : Bits) (hx : x ≠ seed) :
    (book seed h).lookup x = h.lookup x := by
  induction h using List.reverseRecOn with
  | nil => rfl
  | append_singleton h e ih =>
    obtain ⟨y,A⟩ := e
    rw [book_add, MerklePuzzle.Interface.lookup_append, MerklePuzzle.Interface.lookup_single]
    by_cases he : x = y
    · subst y
      simp only [store,hx,ite_false,ite_true,ih]
      cases hh : h.lookup x <;> simp [List.lookup,ih,hh]
    · have hne : (x == y) = false := by simpa using he
      simp only [store,he,ite_false, Option.or_none]
      split
      · exact ih
      · split
        · exact ih
        · simpa [List.lookup,hne] using ih

end CPA
end

end SigabaNeo.Examples.RegevPKE

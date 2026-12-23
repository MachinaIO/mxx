import MxxStd.Machines.Prog.RunDegree
import Batteries.Data.Vector.Lemmas

namespace SigabaNeo.Tape.Prog.StableDegree
open SigabaNeo
abbrev State (k : ℕ) := Fin k → ℕ
def eval (C n d : ℕ) := C*(n+1)^d

theorem eval_mono (C n : ℕ) : Monotone (eval C n) :=
  fun _ _ h => Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by omega) h)

def Bound {k} (p : XProg k) (s o : State k) (d : ℕ) : Prop :=
  ∀ C : ℕ, 1 ≤ C → ∃ t : ℕ → ℕ, PolyCost t d ∧ ∀ n,
    XProg.Ph p (fun i => eval C n (s i)) (t n) (fun i => eval C n (o i))

structure Result {k} (p : XProg k) (s : State k) where
  clock : ℕ
  out : State k
  bound : Bound p s out clock

private theorem term (C d) : PolyCost (fun n => eval C n d) d := ⟨C,fun _ => le_rfl⟩

theorem resultSeq {k} {p q : XProg k} {s : State k}
    (a : Result p s) (b : Result q a.out) :
    Bound (.seq p q) s b.out (max a.clock b.clock) := by
  intro C hC
  obtain ⟨t,ht,ha⟩ := a.bound C hC
  obtain ⟨u,hu,hb⟩ := b.bound C hC
  exact ⟨_,ht.add hu,fun n => (ha n).seq (hb n)⟩

def memo {k} (v : State k) : State k :=
  let slots := Vector.ofFn v
  fun i => slots.get i

@[simp] theorem memo_at {k} (v : State k) (i) : memo v i = v i := by simp [memo]

def join {k} (a b : State k) : State k := memo (fun i => max (a i) (b i))

theorem resultIf {k} {p q : XProg k} {s : State k} (test : Fin k) (bit : Bool)
    (a : Result p s) (b : Result q s) :
    Bound (if bit then .ifBit test p q else .ifBlank test p q)
      s (join a.out b.out) (max a.clock b.clock) := by
  intro C hC
  obtain ⟨t,ht,ha⟩ := a.bound C hC
  obtain ⟨u,hu,hb⟩ := b.bound C hC
  refine ⟨_,by simpa only [Nat.max_zero] using (ht.max hu).add (PolyCost.const 1),fun n l hl => ?_⟩
  obtain ⟨ht',ha'⟩ := ha n l hl
  obtain ⟨hu',hb'⟩ := hb n l hl
  have len i := max_le (ha' i |>.trans (eval_mono C n (le_max_left _ (b.out i))))
    (hb' i |>.trans (eval_mono C n (le_max_right (a.out i) _)))
  cases bit <;> exact ⟨Nat.add_le_add_right (max_le_max ht' hu') 1,fun i => by
    change max _ _ ≤ eval C n (join a.out b.out i)
    simpa only [join,memo_at] using len i⟩

theorem resultLoop {k} {body : XProg k} {s inv : State k} (i : Fin k)
    (h0 : s ≤ inv) (a : Result body inv) (hi : a.out ≤ inv) :
    Bound (.loop i body) s inv (s i + max (supB inv) a.clock) := by
  intro C hC
  obtain ⟨t,ht,ha⟩ := a.bound C hC
  have hcap := term C (supB inv)
  have hclk := (((term C (s i)).mul (((((PolyCost.const 2).mul hcap).add (PolyCost.const 3)).add ht).add (PolyCost.const 1))).add (PolyCost.const 2))
  refine ⟨_, by simpa only [Nat.zero_add,Nat.max_zero] using hclk, fun n l hl => ?_⟩
  let v : State k := fun j => eval C n (inv j)
  have hv : l ≤ v := fun j => (hl j).trans (eval_mono C n (h0 j))
  have htail := ha n (tailB i v) (tailB_le i v)
  have hstep : XProg.loopStepT i body v ≤ v := fun j => (htail.2 j).trans (eval_mono C n (hi j))
  have hmax : supB v ≤ eval C n (supB inv) := XProg.supB_le_of fun j => eval_mono C n (le_supB inv j)
  refine ⟨(XProg.timeBoundT_loop_le_of_inv i body hv hstep).trans ?_, XProg.lenBoundT_loop_le_of_inv i body hv hstep⟩
  dsimp only [roundTimeT]
  apply Nat.add_le_add_right
  apply Nat.mul_le_mul (hl i)
  omega

private theorem resultFrame {k j} {p : XProg j} {s : State k} (e : Fin j ↪ Fin k)
    (a : Result p (fun i => s (e i))) : Bound (.frame e p) s (embedF e s a.out) a.clock := by
  intro C hC
  obtain ⟨t,ht,ha⟩ := a.bound C hC
  refine ⟨t,ht,fun n l hl => ?_⟩
  have h := ha n (fun i => l (e i)) (fun i => hl (e i))
  refine ⟨h.1,fun i => ?_⟩
  simp only [XProg.lenBoundT,embedF]
  cases h' : Turing.MultiTapeTM.partialInv e i with
  | none => exact hl i
  | some j => exact h.2 j

/-- An abstract copy changes the exponent of its destination. A pop leaves its bit output bounded. -/
def primitive {k} (p : Prim k) (s : State k) : State k :=
  match p with
  | .copy i j => Function.update s i (s j)
  | .clear i | .pop _ i => Function.update s i 0
  | _ => s

private theorem updated {k : ℕ} {l : State k} {s : State k} {C n} (h : ∀ i, l i ≤ eval C n (s i))
    (i : Fin k) (v d : ℕ) (hd : v ≤ eval C n d) : ∀ j,
    Function.update l i v j ≤ eval C n (Function.update s i d j) := by
  intro j; by_cases hj : j = i
  · simpa [hj] using hd
  · simpa [Function.update_of_ne hj] using h j

theorem resultPrim {k} (p : Prim k) (s : State k) (h : p.noGrowB = true) :
    Bound (.prog (.prim p)) s (primitive p s) (supB s) := by
  intro C hC
  have hp := ((PolyCost.const 2).mul (term C (supB s))).add (PolyCost.const 3)
  refine ⟨_,by simpa only [Nat.zero_add,Nat.max_zero] using hp,fun n l hl => ?_⟩
  have hh := XProg.supB_le_of fun i => (hl i).trans (eval_mono C n (le_supB s i))
  refine ⟨?_,?_⟩
  · simp only [XProg.timeBoundT,Prog.timeBoundT,Prim.pad_of_noGrowB h,Nat.add_zero]
    omega
  · cases p with
    | clear i => exact updated hl i _ 0 (Nat.zero_le _)
    | copy i j => exact updated hl i _ _ (hl j)
    | carry f i j => exact hl
    | tail i => exact fun j => (tailB_le i l j).trans (hl j)
    | pop i j =>
      apply updated (fun t => (tailB_le i l t).trans (hl t))
      have one : 1 ≤ eval C n 0 := by simpa [eval] using hC
      exact (min_le_left _ _).trans one
    | _ => simp [Prim.noGrowB] at h


private def sequence {k} {p q : XProg k} {s : State k}
    (a : Result p s) (b : Result q a.out) : Result (.seq p q) s :=
  ⟨_,_,resultSeq a b⟩

private def branch {k} {p q : XProg k} {s : State k} (i : Fin k) (b : Bool)
    (a : Result p s) (c : Result q s) :
    Result (if b then .ifBit i p q else .ifBlank i p q) s :=
  ⟨_,_,resultIf i b a c⟩

private def loop {k} {body : XProg k} (i : Fin k) (s : State k)
    (run : (v : State k) → Option (Result body v)) :
    (fuel : ℕ) → (v : State k) → (s ≤ v) → Option (Result (.loop i body) s)
  | 0, _, _ => none
  | fuel+1, v, hv => do
    let a ← run v
    if h : ∀ j, a.out j ≤ v j then
      return ⟨_,_,resultLoop i hv a h⟩
    else
      loop i s run fuel (join v a.out) (fun j => by simpa only [join,memo_at] using (hv j).trans (le_max_left _ (a.out j)))

private def cached {k} {p : XProg k} {s : State k} (a : Result p s) : Result p s :=
  ⟨a.clock, memo a.out, fun C hC => by simpa only [memo_at] using a.bound C hC⟩

private def retag {k} {p q : XProg k} {s : State k}
    (r : Result p s) (ht : p.timeBoundT = q.timeBoundT) (hl : p.lenBoundT = q.lenBoundT) :
    Result q s := ⟨r.clock,r.out,fun C hC => by
      obtain ⟨t,ht',h⟩ := r.bound C hC
      exact ⟨t,ht',fun n l hv => ⟨ht ▸ (h n l hv).1, hl ▸ (h n l hv).2⟩⟩⟩

def analyze (fuel : ℕ) {k} : (p : Prog k) → (s : State k) → Option (Result (.prog p) s)
  | .prim p, s =>
    if h : p.noGrowB = true then some ⟨_,_,resultPrim p s h⟩ else none
  | .coin _, _ => none
  | .seq p q, s => do
    let a ← analyze fuel p s
    let b ← analyze fuel q a.out
    return retag (cached (sequence a b)) rfl rfl
  | .ifBit i p q, s => do
    let a ← analyze fuel p s
    let b ← analyze fuel q s
    return retag (branch i true a b) rfl rfl
  | .ifBlank i p q, s => do
    let a ← analyze fuel p s
    let b ← analyze fuel q s
    return retag (branch i false a b) rfl rfl
  | .loop i p, s => do
    let a ← loop i s (analyze fuel p) fuel s le_rfl
    return retag a rfl rfl

def analyzeX (fuel : ℕ) : {k : ℕ} → (p : XProg k) → (s : State k) → Option (Result p s)
  | _, .prog p, s => analyze fuel p s
  | _, .frame e p, s => do
    let a ← analyzeX fuel p (fun i => s (e i))
    return cached ⟨_,_,resultFrame e a⟩
  | _, .seq p q, s => do
    let a ← analyzeX fuel p s
    let b ← analyzeX fuel q a.out
    return cached (sequence a b)
  | _, .ifBit i p q, s => do
    let a ← analyzeX fuel p s
    let b ← analyzeX fuel q s
    return branch i true a b
  | _, .ifBlank i p q, s => do
    let a ← analyzeX fuel p s
    let b ← analyzeX fuel q s
    return branch i false a b
  | _, .loop i p, s => loop i s (analyzeX fuel p) fuel s le_rfl


/-- Read the certificate on a fixed layout through a decidable comparison. -/
def fits {k} {p : XProg k} {s : State k} (r : Option (Result p s)) (time space : ℕ) : Bool :=
  match r with
  | none => false
  | some a => decide (a.clock ≤ time ∧ ∀ i, a.out i ≤ space)

theorem checked {k} {p : XProg k} {s : State k} {r : Option (Result p s)} {t d : ℕ}
    (hr : fits r t d = true) (C : ℕ) (hC : 1 ≤ C) :
    ∃ f : ℕ → ℕ, PolyCost f t ∧ ∀ n, XProg.Ph p
      (fun i => eval C n (s i)) (f n) (fun _ => eval C n d) := by
  cases r with
  | none => simp [fits] at hr
  | some a =>
    have ok : a.clock ≤ t ∧ ∀ i, a.out i ≤ d := of_decide_eq_true hr
    obtain ⟨f,hf,h⟩ := a.bound C hC
    exact ⟨f,hf.weaken ok.1,fun n l hl => ⟨(h n l hl).1, fun i =>
      ((h n l hl).2 i).trans (eval_mono C n (ok.2 i))⟩⟩

end SigabaNeo.Tape.Prog.StableDegree

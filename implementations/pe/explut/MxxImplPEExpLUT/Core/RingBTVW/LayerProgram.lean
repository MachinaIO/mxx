import MxxImplPEExpLUT.Core.RingBTVW.GrowingBP
import SigabaNeoStd.Lattices.Homomorphic.BoolBuild
import SigabaNeoStd.Lattices.Homomorphic.Depth

/-! Compiling byte tables to shared NAND gates. At each layer one output wire is
materialized per state and all predecessors read that bank of wires. -/

namespace AdvancedEncryption.RingBTVW.LayerProgram
set_option maxRecDepth 4096

open SigabaNeo.Lattices SLP PE.BranchingProgram

private abbrev Source {ι : Type} (p : SLP ι) := {w : Wire ι // Valid p w}

private def extend {ι} {p q : SLP ι} (e : Ext p q) (w : Source p) : Source q :=
  ⟨w.val, w.property.ext e⟩

private structure Emitted {ι : Type} (p : SLP ι) (cost : ℕ) (v : (ι → Bool) → Bool) where
  code : SLP ι
  ext : Ext p code
  length : code.length = p.length + cost
  result : Source code
  value : ∀ x, bv x code result.val = v x

private def lookupCost : ℕ → ℕ
  | 0 => 0
  | n+1 => 2*lookupCost n + 4

private def lookup {ι : Type} (bits : List ι) (p : SLP ι)
    (leaf : List Bool → Source p) :
    Emitted p (lookupCost bits.length) (fun x => bv x p (leaf (bits.map x)).val) :=
  match bits with
  | [] => ⟨p, Ext.refl _, by simp [lookupCost], leaf [], fun _ => rfl⟩
  | b :: tail =>
    let hi := lookup tail p (fun bs => leaf (true::bs))
    let lo := lookup tail hi.code (fun bs => extend hi.ext (leaf (false::bs)))
    let m := muxW lo.code (.input b) hi.result.val lo.result.val
    have spec (x : ι → Bool) := muxW_spec x lo.code (.input b) hi.result.val lo.result.val
      trivial (hi.result.property.ext lo.ext) lo.result.property
    { code := m.1
      ext := hi.ext.trans (lo.ext.trans (spec (fun _ => false)).ext)
      length := by
        have hl : m.1.length = lo.code.length+4 := by simp [m, muxW, notW, addNand]
        rw [hl, lo.length, hi.length]
        simp [lookupCost]; omega
      result := ⟨m.2, (spec (fun _ => false)).valid⟩
      value := by
        intro x
        rw [(spec x).value, bv_ext x lo.ext hi.result.property, hi.value, lo.value]
        change (if x b then _ else bv x hi.code _) = _
        dsimp only [extend]
        rw [bv_ext x hi.ext (leaf (false :: tail.map x)).property]
        simp only [List.map_cons]
        cases x b <;> rfl }

private structure Bank {ι : Type} (k : ℕ) (f : Fin k → (ι → Bool) → Bool) where
  code : SLP ι
  wires : Fin k → Source code
  value : ∀ z x, bv x code (wires z).val = f z x

/-- Append one same-size circuit per state and retain a reference to every output. -/
private def rows {ι : Type} (p : SLP ι) (c : ℕ) (k : ℕ) (f : Fin k → (ι → Bool) → Bool)
    (build : ∀ z q, Ext p q → Emitted q c (f z)) :
    {bk : Bank k f // Ext p bk.code ∧ bk.code.length = p.length+k*c} :=
  match k with
  | 0 => ⟨⟨p, Fin.elim0, fun z => z.elim0⟩, Ext.refl _, by simp⟩
  | j+1 =>
    let old := rows p c j (fun i => f i.castSucc) (fun i => build i.castSucc)
    let new := build (Fin.last j) old.val.code old.property.1
    let wires := Fin.lastCases new.result (fun i => extend new.ext (old.val.wires i))
    ⟨⟨new.code, wires, by
        intro i; refine Fin.lastCases (fun x => ?_) (fun i x => ?_) i
        · simpa [wires] using new.value x
        · simpa [wires, extend, bv_ext x new.ext (old.val.wires i).property]
            using old.val.value i x⟩,
      old.property.1.trans new.ext, by rw [new.length, old.property.2]; ring⟩

abbrev Input (n : ℕ) := Fin (n*8)

def inputBits {n} (x : Growing.Attribute n) (i : Input n) : Bool :=
  GrowingBP.inputBits x (finProdFinEquiv.symm i)

theorem input_encoding {n} (x : Growing.Attribute n) :
    List.ofFn (inputBits x) = Growing.encAttribute n x := by
  rw [List.ofFn_mul, ← GrowingBP.inputBits_encoding]
  congr 1
  apply congrArg List.ofFn
  funext i
  apply congrArg List.ofFn
  funext j
  have h : (⟨i.val*8+j.val, by omega⟩ : Fin (n*8)) = finProdFinEquiv (i,j) :=
    Fin.ext (by change i.val*8+j.val = j.val+8*i.val; omega)
  simp only [h, inputBits, Equiv.symm_apply_apply]

private def byte (bs : List Bool) : Symbol w8 := ⟨ofBits bs % 256, Nat.mod_lt _ (by decide)⟩

private def bits {n} (i : Fin n) := List.ofFn fun j : Fin 8 => finProdFinEquiv (i,j)

private def readByte {n} (x : Input n → Bool) (i : Fin n) := byte ((bits i).map x)

private theorem read_input {n} (x : Growing.Attribute n) (i : Fin n) :
    readByte (inputBits x) i = x i := by
  apply Fin.ext
  change ofBits ((List.ofFn _).map _) % 256 = _
  rw [List.map_ofFn]
  change ofBits (List.ofFn fun j : Fin 8 => GrowingBP.inputBits x (finProdFinEquiv.symm (finProdFinEquiv (i,j)))) % 256 = _
  simp only [Equiv.symm_apply_apply]
  change ofBits (symBits (x i)) % 256 = _
  rw [ofBits_symBits (x i)]
  exact Nat.mod_eq_of_lt (x i).isLt

private def select {n} (p : SLP (Input n)) (i : Fin n) (leaf : Symbol w8 → Source p) :
    Emitted p 1020 (fun x => bv x p (leaf (readByte x i)).val) := by
  have h : lookupCost (bits i).length = 1020 := by simp [bits]; decide
  let r := lookup (bits i) p (fun bs => leaf (byte bs))
  exact ⟨r.code, r.ext, r.length.trans (congrArg (p.length + ·) h), r.result, r.value⟩

/-- Emit the byte multiplexers for all predecessor states, sharing the next layer. -/
private def layer {n S} {f : Fin S → (Input n → Bool) → Bool}
    (old : Bank S f) (i : Fin n) (step : Fin S → Symbol w8 → Fin S) :
    {new : Bank S (fun z x => f (step z (readByte x i)) x) //
      new.code.length = old.code.length+S*1020} := by
  let build (z : Fin S) (q : SLP (Input n)) (e : Ext old.code q) :=
    select q i (fun a => extend e (old.wires (step z a)))
  let out := rows old.code 1020 S (fun z x => f (step z (readByte x i)) x)
    (fun z q e => { build z q e with
      value := fun x => ((build z q e).value x).trans
        ((bv_ext x e (old.wires _).property).trans (old.value _ x)) })
  exact ⟨out.val, out.property.2⟩

private def finalLayer {n S} (i : Fin n) (out : Fin S → Symbol w8 → Bool) :
    {bk : Bank S (fun z x => out z (readByte x i)) // bk.code.length = 1+S*1020} := by
  let p := (notW ([] : SLP (Input n)) .one)
  let source (b : Bool) : Source p.1 :=
    if b then ⟨.one, trivial⟩ else ⟨p.2, (notW_spec (fun _ => false) [] .one trivial).valid⟩
  have hs (b : Bool) (x : Input n → Bool) : bv x p.1 (source b).val = b := by
    cases b with
    | true => rfl
    | false => exact (notW_spec x [] .one trivial).value
  let bk := rows p.1 1020 S (fun z x => out z (readByte x i)) fun z q e =>
    let sel := select q i fun a => extend e (source (out z a))
    { sel with
      value := fun x => (sel.value x).trans ((bv_ext x e (source _).property).trans (hs _ x)) }
  exact ⟨bk.val, bk.property.2⟩

private def layers {n S} (t : ℕ) (pos : Fin t → Fin n)
    (step : Fin t → Fin S → Symbol w8 → Fin S) {f : Fin S → (Input n → Bool) → Bool}
    (last : Bank S f) :
    {bk : Bank S (fun z x =>
      f (Fin.foldl t (fun s i => step i s (readByte x (pos i))) z) x) //
      bk.code.length = last.code.length+t*(S*1020)} :=
  match t with
  | 0 => ⟨last, by simp⟩
  | t+1 => by
    let tail := layers t (fun j => pos j.succ) (fun j => step j.succ) last
    let hd := layer tail.val (pos 0) (step 0)
    refine ⟨hd.val, ?_⟩
    rw [hd.property, tail.property]; ring

private def bitProgram {ι : Type} : Bool → SLP ι × Wire ι
  | true => ([], .one)
  | false => notW [] .one

/-- Code and output wire in the SLP format consumed by both homomorphic evaluators. -/
def compile {S : ℕ} (hS : 0 < S) : (n : ℕ) → Growing.Program S n →
    SLP (Input n) × Wire (Input n)
  | 0, b => bitProgram b
  | t+1, F =>
    let last := finalLayer (Fin.last t) F.out
    let bk := layers t Fin.castSucc F.step last.val
    (bk.val.code, (bk.val.wires ⟨0, hS⟩).val)

theorem empty_length {S} (hS : 0 < S) (F : Growing.Program S 0) :
    (compile hS 0 F).1.length ≤ 1 := by cases F <;> simp [compile, bitProgram, SLP.notW, SLP.addNand]

theorem compile_length {S : ℕ} (hS : 0 < S) (t : ℕ) (F : Growing.Program S (t+1)) :
    (compile hS (t+1) F).1.length = 1+(t+1)*(S*1020) := by
  unfold compile
  rw [(layers ..).property, (finalLayer ..).property]; ring

theorem compile_eval {S} (hS : 0 < S) (n : ℕ) (F : Growing.Program S n)
    (x : Growing.Attribute n) :
    SLP.evalBool (inputBits x) (compile hS n F).1 (compile hS n F).2 =
      Growing.output hS n F x := by
  cases n with
  | zero =>
    change bv _ _ _ = (F : Bool)
    unfold compile
    generalize (F : Bool) = b
    cases b <;> rfl
  | succ t =>
    unfold compile
    change bv _ _ _ = _
    rw [(layers ..).val.value]
    simp only [read_input]
    rfl

end AdvancedEncryption.RingBTVW.LayerProgram

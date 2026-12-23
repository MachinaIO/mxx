import MxxImplPEExpLUT.Core.ExpLUT.Family.LayerReductionSetupCost
import SigabaNeoStd.Machines.Prog.BoundedLoops
import MxxImplPEExpLUT.Core.Utils.TapeBanks
import SigabaNeoStd.Machines.Prog.Lookup

namespace AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup
open SigabaNeo SigabaNeo.Encode SigabaNeo.Tape AdvancedEncryption.ExpLUT.Prog

abbrev Deterministic {k : ℕ} (p : Tape.Prog k) := p.WF ∧ p.CoinFree

namespace Deterministic

theorem seq {p q : Tape.Prog k} (a : Deterministic p) (b : Deterministic q) : Deterministic (p.seq q) :=
  Tape.Prog.wf_coinFree_seq a b

theorem left {p : Tape.Prog k} (j : ℕ) (h : Deterministic p) : Deterministic (PE.TapeBanks.first j p) :=
  Tape.Prog.wf_coinFree_map _ (Fin.castAdd_injective k j) h

theorem right {p : Tape.Prog k} (j : ℕ) (h : Deterministic p) : Deterministic (PE.TapeBanks.second j p) :=
  Tape.Prog.wf_coinFree_map _ (fun x y e => Fin.ext (by simpa using congrArg Fin.val e)) h

theorem prim (p : Tape.Prim k) : Deterministic (Tape.Prog.prim p) := ⟨trivial,rfl⟩

end Deterministic

/-- The field starts at the same bit position for every value of the enclosing fixed codec. -/
structure Field {α β : Type} {m k : ℕ} (src : FixedEnc α m) (dst : FixedEnc β k) (get : α → β) where
  offset : ℕ
  split : ∀ x, ∃ left right : List Bool, left.length = offset ∧ src.enc x = left ++ dst.enc (get x) ++ right

namespace Field
variable {α β γ : Type} {m k j : ℕ} {src : FixedEnc α m} {dst : FixedEnc β k} {last : FixedEnc γ j}

def first (a : FixedEnc α m) (b : FixedEnc β k) : Field (a.prod b) a Prod.fst :=
  ⟨0,fun x => ⟨[],b.enc x.2,rfl,rfl⟩⟩

def second (a : FixedEnc α m) (b : FixedEnc β k) : Field (a.prod b) b Prod.snd :=
  ⟨m,fun x => ⟨a.enc x.1,[],a.length _,by simp [FixedEnc.prod_enc]⟩⟩

def comp {f : α → β} {g : β → γ} (a : Field src dst f) (b : Field dst last g) :
    Field src last (g ∘ f) where
  offset := a.offset+b.offset
  split x := by
    obtain ⟨l,r,len,ha⟩ := a.split x
    obtain ⟨l',r',len',hb⟩ := b.split (f x)
    exact ⟨l++l',r'++r,by simp [len,len'],by rw [ha,hb]; simp [List.append_assoc]⟩

noncomputable def entry {ι : Type} [Enum ι] [DecidableEq ι] (e : FixedEnc β k) (i : ι) :
    Field (FixedEnc.fun e) e (fun (v : ι → β) => v i) where
  offset := Enum.index i*k
  split v := by
    let w := (FixedEnc.fun e).enc v
    let off := Enum.index i*k
    have read : (w.drop off).take k = e.enc (v i) := by
      rw [show (w.drop off).take k = _ from FixedEnc.fun_block e v (Enum.index i) (Enum.index_lt i),Enum.getElem_index]
    have fit : off ≤ w.length := by
      rw [(FixedEnc.fun e).length]
      exact Nat.mul_le_mul_right k (Enum.index_lt i).le
    refine ⟨w.take off,(w.drop off).drop k,by rw [List.length_take,Nat.min_eq_left fit],?_⟩
    change w = _ ++ _ ++ _
    rw [← read,List.append_assoc,List.take_append_drop,List.take_append_drop]

theorem fits {f : α → β} (p : Field src dst f) (x : α) : p.offset+k ≤ m := by
  obtain ⟨l,r,hl,h⟩ := p.split x
  have len := congrArg List.length h
  simp only [List.length_append,src.length,dst.length,hl] at len
  omega

/-- Tape zero keeps the raw secret, tape one accumulates fields in public-key order.
Tape two is cleared between reads. -/
def append (off width : ℕ) : Tape.Prog 3 :=
  .seq (.prim (.copy 2 0)) (.seq (Tape.Prog.tailsP 2 off) (.seq (Tape.Prog.appendP 1 2 width) (.prim (.clear 2))))

theorem append_run {f : α → β} (p : Field src dst f) (x : α) (acc : List Bool) :
    (append p.offset k).run ![src.enc x,acc,[]] = ![src.enc x,acc++dst.enc (f x),[]] := by
  obtain ⟨l,r,len,h⟩ := p.split x
  rw [append,Tape.Prog.run_seq,Tape.Prog.run_copy,Tape.Prog.run_seq,Tape.Prog.run_tailsP,
    Tape.Prog.run_seq,Tape.Prog.run_appendP (by decide),Tape.Prog.run_clear]
  funext i
  fin_cases i <;> simp [h,←len,List.append_assoc,←dst.length (f x)]

end Field

variable (D : Dims) (n : ℕ)
private abbrev r := rEnc D
private abbrev bs := vecE D (BCol (Wb D) D.K)
private abbrev hs := FixedEnc.fun (α := Jh D) (vecE D (Col D.K))
private noncomputable abbrev tailEnc := (r D).prod ((EncW.Layer.floodEnc D n).prod (programEnc D n))
private noncomputable abbrev sampled := (bs D).prod ((hs D).prod (tailEnc D n))

private noncomputable def samples : Field (wordEnc D n) (sampled D n) (fun s => s.2.2) :=
  (Field.second (attributeEnc n) ((instEnc D).prod (sampled D n))).comp (Field.second _ _)

private noncomputable def instancePart : Field (wordEnc D n) (instEnc D) (fun s => s.2.1) :=
  (Field.second (attributeEnc n) ((instEnc D).prod (sampled D n))).comp (Field.first _ _)

/-- A coefficient-ring word from either row family of the circular instance. -/
noncomputable def instanceRing (values : Bool) (c : Coord D) :
    Field (wordEnc D n) (r D) (fun s => if values then coordV D s.2.1 c else coordA D s.2.1 c) := by
  let E := vecE D (Fin (circParamsD D).rows)
  let i := (ρ D).symm c
  let ix := Field.entry (r D) i
  cases values with
  | false =>
    let F := (Field.first E E).comp ix
    refine (instancePart D n).comp (g := fun inst => coordA D inst c) ⟨F.offset,fun inst => ?_⟩
    rw [show (instEnc D).enc inst = (E.prod E).enc (toPair D inst) from rfl]
    simpa [F,Function.comp_def,toPair,i] using F.split (toPair D inst)
  | true =>
    let F := (Field.second E E).comp ix
    refine (instancePart D n).comp (g := fun inst => coordV D inst c) ⟨F.offset,fun inst => ?_⟩
    rw [show (instEnc D).enc inst = (E.prod E).enc (toPair D inst) from rfl]
    simpa [F,Function.comp_def,toPair,i] using F.split (toPair D inst)

noncomputable def sampledB (c : BCol (Wb D) D.K) :
    Field (wordEnc D n) (r D) (fun s => s.2.2.1 c) :=
  ((samples D n).comp (Field.first _ _)).comp (Field.entry _ c)

noncomputable def sampledH (j : Jh D) (c : Col D.K) :
    Field (wordEnc D n) (r D) (fun s => s.2.2.2.1 j c) :=
  ((((samples D n).comp (Field.second _ _)).comp (Field.first _ _)).comp (Field.entry _ j)).comp (Field.entry _ c)

noncomputable def sampledD : Field (wordEnc D n) (r D) (fun s => s.2.2.2.2.1) :=
  (((samples D n).comp (Field.second _ _)).comp (Field.second _ _)).comp (Field.first _ _)

/-- Flooding error in the bottom ciphertext row at a given position and column. -/
noncomputable def bottomFlood (j : Fin n) (c : Col D.K) :
    Field (wordEnc D n) (r D) (fun s => s.2.2.2.2.2.1.2.1 j c) :=
  (((((((((samples D n).comp (Field.second _ _)).comp (Field.second _ _)).comp (Field.second _ _)).comp
    (Field.first _ _)).comp (Field.second _ _)).comp (Field.first _ _)).comp (Field.entry _ j)).comp (Field.entry _ c))

private noncomputable def flooding : Field (wordEnc D n) (EncW.Layer.floodEnc D n)
    (fun s => s.2.2.2.2.2.1) :=
  ((((samples D n).comp (Field.second _ _)).comp (Field.second _ _)).comp (Field.second _ _)).comp (Field.first _ _)

noncomputable def autoFlood (j : Fin D.b) (d : Dig D.K) (c : Col D.K) :=
  (((((flooding D n).comp (Field.first _ _)).comp (Field.entry _ j)).comp (Field.entry _ d)).comp (Field.entry _ c))

noncomputable def inputFlood (j : Fin n) (d : Dig D.K) (c : Col D.K) :=
  (((((((flooding D n).comp (Field.second _ _)).comp (Field.second _ _)).comp (Field.first _ _)).comp
    (Field.entry _ j)).comp (Field.entry _ d)).comp (Field.entry _ c))

noncomputable def initialFlood (c : Col D.K) :=
  (((((flooding D n).comp (Field.second _ _)).comp (Field.second _ _)).comp (Field.second _ _)).comp (Field.entry _ c))

/-- The programming vector for one column is contiguous in the raw state. -/
noncomputable def columnField (i : PrI (setting D) (Fin n)) :
    Field (wordEnc D n) (FixedEnc.fun (α := Wb D) Prog.bitEnc) (fun s => s.2.2.2.2.2.2 i) :=
  (((((samples D n).comp (Field.second _ _)).comp (Field.second _ _)).comp
    (Field.second _ _)).comp (Field.second _ _)).comp (Field.entry _ i)

noncomputable abbrev publicData (s : Raw D n) :=
  redPub s.2.1 s.2.2.1 s.2.2.2.1 s.2.2.2.2.1

noncomputable def publicBEntry (row : Fin 2) (col : BCol (Wb D) D.K) :
    Field (wordEnc D n) (r D) (fun s => (publicData D n s).B row col) := by
  by_cases h : row = 0
  · subst row; cases col <;> exact instanceRing D n false (.inl _)
  · have eq : row = 1 := by apply Fin.ext; omega
    subst row; cases col <;> exact sampledB D n _

noncomputable def publicHEntry (j : Jh D) (row : Fin 2) (col : Col D.K) :
    Field (wordEnc D n) (r D) (fun s => (publicData D n s).H j row col) := by
  by_cases h : row = 0
  · subst row; exact instanceRing D n false (.inr (.inr (j,col)))
  · have eq : row = 1 := by apply Fin.ext; omega
    subst row; exact sampledH D n j col

noncomputable def publicDEntry (row : Fin 2) :
    Field (wordEnc D n) (r D) (fun s => (publicData D n s).d row) := by
  by_cases h : row = 0
  · subst row; exact instanceRing D n false (.inr (.inl ()))
  · have eq : row = 1 := by apply Fin.ext; omega
    subst row; exact sampledD D n

/-- Append ring words from independently addressed fields in serialization order. -/
noncomputable def gather {α : Type} {m : ℕ} {src : FixedEnc α m} {ι : Type}
    {get : ι → α → Rg D} (fields : ∀ i, Field src (r D) (get i)) :
    List ι → Tape.Prog 3
  | [] => .prim (.copy 0 0)
  | i::is => (Field.append (fields i).offset (D.N*D.K)).seq (gather fields is)

theorem gather_run {α : Type} {m : ℕ} {src : FixedEnc α m} {ι : Type}
    {get : ι → α → Rg D} (fields : ∀ i, Field src (r D) (get i))
    (is : List ι) (x : α) (acc : List Bool) :
    (gather D fields is).run ![src.enc x,acc,[]] =
      ![src.enc x,acc ++ is.flatMap (fun i => (r D).enc (get i x)),[]] := by
  induction is generalizing acc with
  | nil => simp [gather,Tape.Prog.run_copy]
  | cons i is ih => rw [gather,Tape.Prog.run_seq,Field.append_run (fields i),ih]; simp [List.append_assoc]

private abbrev bc (D : Dims) := Fin 2 × BCol (Wb D) D.K
private abbrev hc (D : Dims) := Jh D × (Fin 2 × Col D.K)

noncomputable def publicPrefix : Tape.Prog 3 :=
  (gather D (fun i : bc D => publicBEntry D n i.1 i.2) Enum.list).seq
    (gather D (fun i : hc D => publicHEntry D n i.1 i.2.1 i.2.2) Enum.list)

noncomputable def publicSuffix : Tape.Prog 3 := gather D (publicDEntry D n) Enum.list

theorem publicPrefix_run (s : Raw D n) (acc : List Bool) :
    (publicPrefix D n).run ![(wordEnc D n).enc s,acc,[]] =
      ![(wordEnc D n).enc s,acc ++ (matE D (Fin 2) (BCol (Wb D) D.K)).enc (publicData D n s).B ++
        (FixedEnc.fun (α := Jh D) (matE D (Fin 2) (Col D.K))).enc (publicData D n s).H,[]] := by
  let b := fun i : bc D => publicBEntry D n i.1 i.2
  let h := fun i : hc D => publicHEntry D n i.1 i.2.1 i.2.2
  change ((gather D b Enum.list).seq (gather D h Enum.list)).run _ = _
  erw [Tape.Prog.run_seq,gather_run D b Enum.list s acc,gather_run D h Enum.list s]
  simp [bc,hc,Enum.list,FixedEnc.fun,FixedEnc.encList,matE,r,List.product,List.flatMap_assoc,List.flatMap_map,Function.comp_def,List.append_assoc]

theorem publicSuffix_run (s : Raw D n) (acc : List Bool) :
    (publicSuffix D n).run ![(wordEnc D n).enc s,acc,[]] =
      ![(wordEnc D n).enc s,acc ++ (vecE D (Fin 2)).enc (publicData D n s).d,[]] := by
  erw [publicSuffix,gather_run D (publicDEntry D n) Enum.list s acc]
  simp [vecE,FixedEnc.fun,FixedEnc.encList,r,List.flatMap_map]

theorem tails_count (off : ℕ) :
    (Tape.Prog.tailsP (2 : Fin 3) off).LoopFree ∧ (Tape.Prog.tailsP (2 : Fin 3) off).pcount = off+1 := by
  induction off with
  | zero => exact ⟨trivial,rfl⟩
  | succ off ih => exact ⟨⟨trivial,ih.1⟩,by simp [Tape.Prog.tailsP,Tape.Prog.pcount,ih.2]; omega⟩

theorem field_resources {α β : Type} {m k : ℕ} {src : FixedEnc α m} {dst : FixedEnc β k}
    {f : α → β} (field : Field src dst f) (x : α) :
    (Field.append field.offset k).LoopFree ∧ (Field.append field.offset k).pcount ≤ 2*m+4 := by
  have fit := field.fits x
  refine ⟨⟨trivial,(tails_count _).1,Tape.Prog.loopFree_appendP ..,trivial⟩,?_⟩
  simp only [Field.append,Tape.Prog.pcount,(tails_count _).2,Tape.Prog.pcount_appendP]
  omega

theorem field_cert (o w : ℕ) : Deterministic (Field.append o w) :=
  (Deterministic.prim _).seq (Deterministic.seq ⟨Tape.Prog.wf_tailsP ..,Tape.Prog.coinFree_tailsP ..⟩
    (Deterministic.seq ⟨Tape.Prog.wf_appendP ..,Tape.Prog.coinFree_appendP ..⟩ (Deterministic.prim _)))

theorem gather_cert {α : Type} {m : ℕ} {src : FixedEnc α m} {ι : Type}
    {get : ι → α → Rg D} (fields : ∀ i, Field src (r D) (get i)) (is : List ι) :
    Deterministic (gather D fields is) := by
  induction is with
  | nil => exact Deterministic.prim _
  | cons i is ih => exact (field_cert ..).seq ih

theorem gather_resources {α : Type} {m : ℕ} {src : FixedEnc α m} {ι : Type}
    {get : ι → α → Rg D} (fields : ∀ i, Field src (r D) (get i)) (is : List ι) (x : α) :
    let p := gather D fields is
    p.WF ∧ p.CoinFree ∧ p.LoopFree ∧ p.pcount ≤ is.length*(2*m+4)+1 := by
  induction is with
  | nil => exact ⟨trivial,rfl,trivial,by simp [gather,Tape.Prog.pcount]⟩
  | cons i is ih =>
    let o := (fields i).offset
    let k := D.N*D.K
    have fit : o+k ≤ m := (fields i).fits x
    have cert : (Field.append o k).WF ∧ (Field.append o k).CoinFree :=
      Tape.Prog.wf_coinFree_seq ⟨trivial,rfl⟩ (Tape.Prog.wf_coinFree_seq
        ⟨Tape.Prog.wf_tailsP ..,Tape.Prog.coinFree_tailsP ..⟩
        (Tape.Prog.wf_coinFree_seq ⟨Tape.Prog.wf_appendP ..,Tape.Prog.coinFree_appendP ..⟩ ⟨trivial,rfl⟩))
    have free : (Field.append o k).LoopFree := ⟨trivial,(tails_count o).1,Tape.Prog.loopFree_appendP ..,trivial⟩
    have ⟨wf,det,lf,count⟩ := ih
    have pair := Tape.Prog.wf_coinFree_seq cert ⟨wf,det⟩
    refine ⟨pair.1,pair.2,⟨free,lf⟩,?_⟩
    change (Field.append o k).pcount+(gather D fields is).pcount ≤ _
    simp only [Field.append,Tape.Prog.pcount,(tails_count o).2,Tape.Prog.pcount_appendP,
      List.length_cons,Nat.succ_mul]
    simp only [Nat.zero_mul,Nat.zero_add,←two_mul] at *
    omega

/-- The programmed matrices occupy the middle four fields of the public-key codec. -/
noncomputable def middleWord {layers : ℕ} (pk : MPK (setting D) (Wb D) (Jh D) (Fin layers)) :=
  (FixedEnc.fun (α := Fin layers) (vecE D (Col D.K))).enc pk.a ++
    (matE D (Fin 2) (Col D.K)).enc pk.A0 ++
    (FixedEnc.fun (α := Fin layers) (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))).enc pk.Ain ++
    (FixedEnc.fun (α := Fin D.b) (FixedEnc.fun (α := Dig D.K) (matE D (Fin 2) (Col D.K)))).enc pk.Aaut

noncomputable abbrev keyOfRaw (w : ℕ) (s : Raw D n) :=
  let core := redCore s.2.1 s.2.2.1 s.2.2.2.1 s.2.2.2.2.1
  (view2 (helperMap D) w (publicData D n s) (fun j => (s.1 j).val) s.2.2.2.2.2.2 core s.2.2.2.2.2.1).1

noncomputable def programmedKey (S t : ℕ) (s : Raw (dimensions (address S) (t+1)) (t+1)) :=
  let d := dimensions (address S) (t+1)
  let sec := toSecret S t s
  (view2 (helperMap d) S sec.publicData (fun i => (sec.attributeValue i).val) sec.programming sec.core sec.flood).1

theorem programmedKey_eq (S t : ℕ) (s : Raw (dimensions (address S) (t+1)) (t+1)) :
    programmedKey S t s = keyOfRaw (dimensions (address S) (t+1)) (t+1) S s := by
  dsimp only [programmedKey,keyOfRaw,toSecret,publicData]

open PE.TapeBanks

private def assemble {k : ℕ} (front suffix : Tape.Prog 3) (middle : Tape.Prog (3+k)) :=
  (first k front).seq (middle.seq (first k (suffix.seq ((Tape.Prog.prim (.copy 0 1)).seq (.prim (.clear 1))))))

private theorem assemble_run {k : ℕ} (front suffix : Tape.Prog 3) (middle : Tape.Prog (3+k))
    (raw a b c : List Bool) (scr : Store k)
    (hp : front.run ![raw,[],[]] = ![raw,a,[]])
    (hm : middle.run (banks ![raw,a,[]] scr) = banks ![raw,b,[]] scr)
    (hs : suffix.run ![raw,b,[]] = ![raw,c,[]]) :
    (assemble front suffix middle).run (banks ![raw,[],[]] scr) = banks ![c,[],[]] scr := by
  rw [assemble,Tape.Prog.run_seq,first_run,hp,Tape.Prog.run_seq,hm,first_run,Tape.Prog.run_seq,hs,
    Tape.Prog.run_seq,Tape.Prog.run_copy,Tape.Prog.run_clear]
  apply congrArg (fun v => banks v scr)
  funext i; fin_cases i <;> rfl

noncomputable def publicProgram {k : ℕ} (middle : Tape.Prog (3+k)) : Tape.Prog (3+k) :=
  assemble (publicPrefix D n) (publicSuffix D n) middle

theorem publicProgram_cert {k : ℕ} (p : Tape.Prog (3+k)) (h : Deterministic p) :
    Deterministic (publicProgram D n p) :=
  (Deterministic.left _ ((gather_cert ..).seq (gather_cert ..))).seq
    (h.seq (Deterministic.left _ ((gather_cert ..).seq ((Deterministic.prim _).seq (Deterministic.prim _)))))

set_option maxRecDepth 6000 in
theorem publicProgram_run {k : ℕ} (S t : ℕ) (hS : 0 < S) (s : Raw (dimensions (address S) (t+1)) (t+1))
    (middle : Tape.Prog (3+k)) (scratch : Store k)
    (compute : ∀ acc, middle.run (banks ![(wordEnc _ (t+1)).enc s,acc,[]] scratch) =
      banks ![(wordEnc _ (t+1)).enc s,acc++middleWord _ (programmedKey S t s),[]] scratch)
    (i : CInst (dimensions (address S) (t+1))) :
    (publicProgram (dimensions (address S) (t+1)) (t+1) middle).run
      (banks ![(wordEnc _ (t+1)).enc s,[],[]] scratch) =
      banks ![(rawSpec S t hS i).pub s,[],[]] scratch := by
  let d := dimensions (address S) (t+1)
  let pk := programmedKey S t s
  let raw := (wordEnc d (t+1)).enc s
  let pre := (matE d (Fin 2) (BCol (Wb d) d.K)).enc pk.B ++
    (FixedEnc.fun (α := Jh d) (matE d (Fin 2) (Col d.K))).enc pk.H
  let mid := middleWord d pk
  let post := (vecE d (Fin 2)).enc pk.d
  have enc : pre ++ mid ++ post = (rawSpec S t hS i).pub s := by
    change pre ++ mid ++ post = (mpkEncAt d (t+1)).enc pk
    simp only [pre,mid,post,middleWord,mpkEncAt,FixedEnc.comap,FixedEnc.prod_enc,List.append_assoc]
  rw [← enc]
  apply assemble_run (publicPrefix d (t+1)) (publicSuffix d (t+1)) middle raw pre (pre++mid) ((pre++mid)++post) scratch
  · dsimp only [pre]
    rw [show pk.B = (publicData d (t+1) s).B from rfl,show pk.H = (publicData d (t+1) s).H from rfl]
    simpa only [List.nil_append] using publicPrefix_run d (t+1) s []
  · exact compute pre
  · dsimp only [post]
    rw [show pk.d = (publicData d (t+1) s).d from rfl]
    exact publicSuffix_run d (t+1) s (pre++mid)

noncomputable def publicEnvelope (D : Dims) (n : ℕ) :=
  let scan := 2*EncW.fixedSize (wordEnc D n)+4
  60*((2*(D.mb+D.K))*scan+1) + 60*((D.b*2*(2*(2*D.K)))*scan+1) +
    60*(2*scan+1) + 120

private theorem gather_size {α : Type} {m : ℕ} {src : FixedEnc α m} {ι : Type}
    {get : ι → α → Rg D} (fields : ∀ i, Field src (r D) (get i)) (is : List ι) (x : α) :
    (gather D fields is).size ≤ 60*(is.length*(2*m+4)+1) := by
  have h := gather_resources D fields is x
  exact (Tape.Prog.size_le_pcount _ h.2.2.1).trans (Nat.mul_le_mul_left _ h.2.2.2)

set_option maxRecDepth 12000 in
set_option maxHeartbeats 1400000 in
theorem publicProgram_size {k : ℕ} (mid : Tape.Prog (3+k)) (s : Raw D n) :
    (publicProgram D n mid).size ≤ publicEnvelope D n + mid.size := by
  let L := EncW.fixedSize (wordEnc D n)
  have a := gather_size D (m := L) (fun i : bc D => publicBEntry D n i.1 i.2) Enum.list s
  have b := gather_size D (m := L) (fun i : hc D => publicHEntry D n i.1 i.2.1 i.2.2) Enum.list s
  have c := gather_size D (m := L) (publicDEntry D n) Enum.list s
  rw [show (Enum.list (α := bc D)).length = 2*(D.mb+D.K) by simp [bc,BCol,Wb,Enum.length_prod,Prog.len_sum,Prog.len_fin]] at a
  rw [show (Enum.list (α := hc D)).length = D.b*2*(2*(2*D.K)) by simp [hc,Jh,Col,Enum.length_prod,Prog.len_fin]] at b
  rw [Prog.len_fin] at c
  have h : ((Tape.Prog.prim (.copy 0 1)).seq (.prim (.clear 1)) : Tape.Prog 3).size ≤ 120 := by decide
  simp only [Tape.Prog.size_seq] at h
  simp only [publicProgram,assemble,first,Tape.Prog.size_seq,Tape.Prog.size_map,publicPrefix,publicSuffix,publicEnvelope]
  apply (Nat.add_le_add (Nat.add_le_add a b) (Nat.add_le_add_left (Nat.add_le_add c h) mid.size)).trans
  exact (show ∀ a b m c h : ℕ, a+b+(m+(c+h)) ≤ a+b+c+h+m from by intros; omega) _ _ _ _ _

theorem publicEnvelope_loops {k d : ℕ} (mid : Tape.Prog (3+k)) (s : Raw D n) (hm : mid.BoundedLoops d) :
    (publicProgram D n mid).BoundedLoops d := by
  have a := (gather_resources D (fun i : bc D => publicBEntry D n i.1 i.2) Enum.list s).2.2.1
  have b := (gather_resources D (fun i : hc D => publicHEntry D n i.1 i.2.1 i.2.2) Enum.list s).2.2.1
  have c := (gather_resources D (publicDEntry D n) Enum.list s).2.2.1
  exact ⟨.map _ _ (.straight ⟨a,b⟩),hm,.map _ _ (.straight ⟨c,trivial,trivial⟩)⟩

end AdvancedEncryption.ExpLUT.LayerFamily.ReductionSetup

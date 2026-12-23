import MxxStd.Machines.Prog.FamilyCost
import Lean
open Lean Meta Elab Tactic

/-! Read an explicit power bound from a compiled polynomial cost certificate. Arithmetic nodes carry their multiplicative constants separately, so each sum takes the
maximum degree of its operands. The kernel checks the resulting power bound. -/

namespace SigabaNeo.PolynomialWitness
open Cslib SigabaNeo Filter

private theorem prefixBound {f : ℕ → ℕ} {d : ℕ} (h : f ≤ᶠ[atTop] (·^d)) : PolyCost f d := by
  obtain ⟨m,hm⟩ := eventually_atTop.mp h
  obtain ⟨C,hC⟩ := (Set.finite_Iio m).image f |>.exists_le
  refine ⟨C+1,fun n => ?_⟩
  by_cases hn : n < m
  · exact (hC _ ⟨n,hn,rfl⟩).trans ((Nat.le_succ _).trans (Nat.le_mul_of_pos_right _ (Nat.pow_pos (by omega))))
  · exact (hm n (by omega)).trans ((Nat.pow_le_pow_left (by omega) d).trans (Nat.le_mul_of_pos_left _ (by omega)))

private theorem explicitBounds {f : ℕ → ℕ} (h : PolynomiallyBounded f) : ∃ C d, ∀ n, f n ≤ C*(n+1)^d := by
  obtain ⟨d,h⟩ := h
  exact ⟨Classical.choose (prefixBound h), d, Classical.choose_spec (prefixBound h)⟩

private theorem eventualBounds {f : ℕ → ℕ} (h : ∃ C d, ∀ n, f n ≤ C*(n+1)^d) : PolynomiallyBounded f := by
  obtain ⟨C,d,h⟩ := h
  exact ⟨d+1, by
    filter_upwards [eventually_ge_atTop 1,eventually_ge_atTop (C*2^d)] with n hn hC
    calc f n ≤ _ := h n
         _ ≤ C*(2*n)^d := Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (by omega) _)
         _ = (C*2^d)*n^d := by rw [mul_pow,mul_assoc]
         _ ≤ n*n^d := Nat.mul_le_mul_right _ hC
         _ = n^(d+1) := (pow_succ' n d).symm⟩

private theorem explicitIff {f : ℕ → ℕ} : PolynomiallyBounded f ↔ ∃ C d, ∀ n, f n ≤ C*(n+1)^d :=
  ⟨explicitBounds,eventualBounds⟩

private theorem tagged {f : ℕ → ℕ} {d : ℕ} (h : PolyCost f d) : f ≤ᶠ[atTop] (·^(d+1)) := by
  obtain ⟨C,h⟩ := h
  filter_upwards [eventually_ge_atTop 1, eventually_ge_atTop (C*2^d)] with n hn hc
  calc f n ≤ _ := h n
       _ ≤ C*(2*n)^d := Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (by omega) _)
       _ = (C*2^d)*n^d := by rw [mul_pow,mul_assoc]
       _ ≤ n*n^d := Nat.mul_le_mul_right _ hc
       _ = n^(d+1) := (pow_succ' n d).symm

private theorem asTagged {f : ℕ → ℕ} {d : ℕ} (h : PolyCost f d) : PolynomiallyBounded f :=
  ⟨d+1, tagged h⟩

private def precise (e : Expr) : MetaM Expr := do
  let ev := e.getAppArgs[3]!
  if ev.isAppOf ``tagged then return ev.getAppArgs.back!
  mkAppM ``prefixBound #[ev]

private theorem moveDegree {f g : ℕ → ℕ} (h : f = g) {d : ℕ} (hd : f ≤ᶠ[atTop] (·^d)) :
    g ≤ᶠ[atTop] (·^d) := h ▸ hd

private theorem packCost {f : ℕ → ℕ} {d : ℕ} (C : ℕ) (h : ∀ n, f n ≤ C*(n+1)^d) :
    PolyCost f d := ⟨C,h⟩

private theorem present {f : ℕ → ℕ} {d : ℕ} (p : PolyCost f d) :
    ∃ C d, ∀ n, f n ≤ C*(n+1)^d :=
  ⟨Classical.choose p,d,Classical.choose_spec p⟩

private theorem reroute {f g : ℕ → ℕ} (eq : f = g) {d : ℕ} (p : PolyCost f d) :
    PolyCost g d := eq ▸ p

private partial def underCongr (h : Expr) : MetaM Expr := do
  let v := h.consumeMData
  let args := v.getAppArgs
  match v.getAppFn.constName? with
  | some ``Eq.symm => mkEqSymm (← underCongr args.back!)
  | some ``id => underCongr args.back!
  | some ``congrArg => pure args.back!
  | _ => throwError "unexpected congruence {v.getAppFn}"

private abbrev Cache := IO.Ref (Std.HashMap Expr Expr)
mutual
private partial def expose (cache : Cache) (input : Expr) : MetaM Expr := do
  if let some v := (← cache.get).get? input then return v
  let v ← exposeCore cache input
  cache.modify (·.insert input v)
  return v
private partial def exposeCore (cache : Cache) (input : Expr) : MetaM Expr := do
  let expose := expose cache
  if input.isRawNatLit then return input
  checkSystem "expose"
  let e := input.consumeMData
  let args := e.getAppArgs
  let f := e.getAppFn
  let tail (n : Nat) := args.extract n args.size
  match f with
  | .letE _ _ a g _ => expose (mkAppN (g.instantiate1 a) args)
  | .lam .. =>
    if args.isEmpty then return e
    expose (f.beta args)
  | .proj _ i s =>
    let a ← expose s
    let .const cn _ := a.getAppFn | throwError "bad project"
    let .ctorInfo c ← getConstInfo cn | throwError "bad project {cn}"
    expose (mkAppN a.getAppArgs[c.numParams+i]! args)
  | .const n us =>
    let info ← getConstInfo n
    if info.isCtor then return e
    for (old,new) in [(``PolynomiallyBounded.add,``PolyCost.add),
        (``PolynomiallyBounded.mul,``PolyCost.mul),(``PolynomiallyBounded.max,``PolyCost.max)] do
      if n == old then
        let h1 ← precise (← expose args[2]!)
        let h2 ← precise (← expose args[3]!)
        return ← expose (← mkAppM ``asTagged #[← mkAppM new #[h1,h2]])
    if n == ``PolynomiallyBounded.mono_of_le then
      let h ← precise (← expose args[2]!)
      return ← expose (← mkAppM ``asTagged #[← mkAppM ``PolyCost.mono #[h,args[3]!]])
    for (old,new) in [(``PolynomiallyBounded.tsub,``PolyCost.sub),(``PolynomiallyBounded.div,``PolyCost.div)] do
      if n == old then
        let h ← precise (← expose args[1]!)
        return ← expose (← mkAppM ``asTagged #[← mkAppM new #[h,args[2]!]])
    -- Preserve the explicit degree across conversion to the eventual unit-coefficient bound.
    if n == ``eventualBounds then
      let outer ← expose args[1]!
      let inner ← expose outer.getAppArgs[3]!
      let d := inner.getAppArgs[2]!
      let bound := inner.getAppArgs[3]!
      let p ← mkAppOptM ``packCost #[some args[0]!,some d,some outer.getAppArgs[2]!,some bound]
      return ← expose (← mkAppM ``asTagged #[p])
    if n == ``explicitBounds then
      let h ← precise (← expose args[1]!)
      return ← expose (← mkAppM ``present #[h])
    if n == ``PolynomiallyBounded.id then return ← expose (← mkAppM ``asTagged #[mkConst ``PolyCost.index])
    if n == ``PolynomiallyBounded.const then
      return ← expose (← mkAppM ``asTagged #[← mkAppM ``PolyCost.const #[args[0]!]])
    if n == ``PolynomiallyBounded.pow then
      let h ← precise (← expose args[1]!)
      return ← expose (← mkAppM ``asTagged #[← mkAppM ``PolyCost.pow #[h,args[2]!]])
    if n == ``Cslib.polynomiallyBounded_iff_le then
      return ← expose (mkAppN (mkConst ``explicitIff) args)
    if n == ``Exists.casesOn then
      let p ← expose args[3]!
      unless p.isAppOf ``Exists.intro do throwError "bad exists {p.getAppFn}"
      return ← expose (mkAppN (args[4]!.beta (p.getAppArgs.extract 2 4)) (tail 5))
    if n == ``And.casesOn then
      let p ← expose args[3]!
      unless p.isAppOf ``And.intro do throwError "bad and {p.getAppFn}"
      return ← expose (mkAppN (args[4]!.beta (p.getAppArgs.extract 2 4)) (tail 5))
    if n == ``Eq.rec then
      if (← zetaReduce (← inferType args[3]!)).headBeta.isAppOf ``PolynomiallyBounded then
        let orig ← expose args[3]!
        let h ← precise orig
        let p ← mkAppOptM ``reroute #[none, none, some (← underCongr args[5]!),none,some h]
        return ← expose (← mkAppM ``asTagged #[p])
      -- Dependent elimination on an environment often transports a function before applying it.
      if args.size > 6 then return ← expose (mkAppN args[3]! (tail 6))
      let ty ← inferType args[3]!
      let rt ← inferType e
      let tgt ← whnf rt
      if tgt.isAppOf ``Exists then
        let orig ← expose args[3]!
        let wit := orig.getAppArgs[2]!
        let opaqueW ← mkAppM ``Classical.choose #[e]
        let c ← mkAppM ``Classical.choose_spec #[e]
        if ty.getAppFn.constName? == some ``PolyCost then
          return ← mkAppOptM ``Exists.intro #[some tgt.getAppArgs[0]!,some tgt.getAppArgs[1]!,some opaqueW,some c]
        if ← isDefEq (← inferType orig) rt then return orig
        let az ← underCongr args[5]!
        let mv ← mkAppOptM ``moveDegree #[none,none,some az,some wit,some orig.getAppArgs[3]!]
        if ← isDefEq (← inferType mv) (tgt.getAppArgs[1]!.beta #[wit]) then
          return ← mkAppOptM ``Exists.intro #[some tgt.getAppArgs[0]!,some tgt.getAppArgs[1]!,some wit,some mv]
        throwError "cannot transport the degree witness along {args[5]!.getAppFn}"
      throwError "nonexistential cast {ty.getAppFn.constName?} to {rt.getAppFn.constName?}"
    if let .recInfo r := info then
      let major := r.getMajorIdx
      let v ← expose args[major]!
      let rebuilt := mkAppN f (args.set! major v)
      if let some w ← reduceRecMatcher? rebuilt then return ← expose w
    if let some _ := info.value? (allowOpaque := true) then
      return ← expose ((← instantiateValueLevelParams info us (allowOpaque := true)).beta args)
    throwError "unsupported {n} ({args.size} arguments)"
  | _ => throwError "stuck head {f}"

end

/-- Recover a polynomial certificate and check that its degree fits the requested bound. -/
elab "extract_poly_cost " certificate:term : tactic => do
  let h ← elabTerm certificate none
  let e ← expose (← IO.mkRef {}) h
  unless e.isAppOf ``Exists.intro do throwError "expected an explicit polynomial bound"
  let proof ← precise e
  let goal ← getMainTarget
  unless goal.isAppOfArity ``PolyCost 2 do throwError "expected a PolyCost goal"
  let degree ← reduce (← inferType proof).getAppArgs.back!
  let cap := goal.getAppArgs[1]!
  let result ← if ← isDefEq degree cap then
    pure proof
  else
    let some actual := ← getNatValue? degree | throwError "could not evaluate polynomial degree {degree}"
    let some allowed := ← getNatValue? cap | throwError "could not evaluate the degree bound {cap}"
    unless actual ≤ allowed do throwError "the certificate gives degree {actual}, above the requested {allowed}"
    let leProof ← mkDecideProof (← mkAppM ``LE.le #[degree, cap])
    mkAppM ``PolyCost.weaken #[proof, leProof]
  closeMainGoalUsing `extract_poly_cost fun _ _ => pure result

end SigabaNeo.PolynomialWitness

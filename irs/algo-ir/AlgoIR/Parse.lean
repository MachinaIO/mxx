import AlgoIR.Print

/-!
# Parser for the LaTeX form

Untrusted: it only proposes a program, and each algorithm module proves that the program prints
back to the reviewed file. Whitespace is free on input; `algoir gen` rewrites the file in the
canonical layout of `Program.print`.
-/

namespace AlgoIR.Parse

/-- Tokens are names, commands (with their backslash), numerals, single symbols and the whole text
of a `\Note`. -/
partial def tokenize (cs : List Char) (acc : Array String := #[]) : Array String :=
  match cs with
  | [] => acc
  | c :: rest =>
    if c.isWhitespace then tokenize rest acc
    else if c == '%' then tokenize (rest.dropWhile (· != '\n')) acc
    else if c == '\\' || c.isAlpha then
      let word := rest.takeWhile Char.isAlpha
      let acc := acc.push (String.ofList (c :: word))
      match word == "Note".toList && c == '\\', rest.drop word.length with
      | true, '{' :: rest =>
        let text := rest.takeWhile (· != '}')
        tokenize (rest.drop (text.length + 1)) (acc.push (String.ofList text))
      | _, rest => tokenize rest acc
    else if c.isDigit then
      let digits := rest.takeWhile Char.isDigit
      tokenize (rest.drop digits.length) (acc.push (String.ofList (c :: digits)))
    else tokenize rest (acc.push c.toString)

abbrev P := StateT Nat (ReaderT (Array String) (Except String))

def peek : P String := return (← read).getD (← get) "end of file"

def next : P String := do
  let t ← peek
  modify (· + 1)
  return t

def fail {α : Type} (expected : String) : P α := do
  let i ← get
  let near := " ".intercalate ((← read).extract (i - 8) i).toList
  throw s!"expected {expected} but found `{← peek}` after `{near}`"

def expect (ts : List String) : P Unit := ts.forM fun t => do
  if (← peek) == t then modify (· + 1) else fail s!"`{t}`"

/-- Consume the tokens if they come next. -/
def accept (ts : List String) : P Bool := do
  let i ← get
  if (← read).extract i (i + ts.length) == ts.toArray then
    set (i + ts.length)
    return true
  return false

def varName : P String := do
  if isName (← peek).toList then next else fail "a variable"

def word : P String := do
  let t ← peek
  if t.all Char.isAlpha && t != "" then next else fail "a function name"

/-- One or more of `p`, separated by commas. -/
def commas {α : Type} (p : P α) : P (List α) := do
  let mut xs := #[← p]
  while ← accept [","] do xs := xs.push (← p)
  return xs.toList

mutual
partial def cmp : P Expr := do
  if ← accept ["\\forall"] then
    let (i, n) ← bound
    expect [":"]
    let a ← low
    expect ["="]
    return .eq (.family i n a) (.family i n (← low))
  let a ← low
  if ← accept ["<"] then return .lt a (← low)
  if ← accept ["\\le"] then return .lt a (.add (← low) (.nat 1))
  if ← accept ["="] then return .eq a (← low)
  if ← accept ["\\ne"] then return .eq (.eq a (← low)) (.nat 0)
  return a

/-- Sums and remainders. -/
partial def low : P Expr := do
  if ← accept ["\\sum", "_", "{"] then
    let (i, n) ← bound
    expect ["}"]
    return .sum i n (← if (← peek) == "\\sum" then low else product)
  let a ← arith
  if ← accept ["\\bmod"] then return .mod a (← power) else return a

partial def arith : P Expr := do
  let mut a ← if ← accept ["-"] then pure (Expr.sub (.nat 0) (← product)) else product
  repeat
    if ← accept ["+"] then a := .add a (← product)
    else if ← accept ["-"] then a := .sub a (← product)
    else break
  return a

partial def product : P Expr := do
  let mut a ← power
  repeat
    if (← accept ["\\cdot"]) || (← startsAtom) then a := .mul a (← power) else break
  return a

/-- Whether the next token can begin a factor written without `\cdot`. -/
partial def startsAtom : P Bool := do
  let t ← peek
  return isName t.toList ||
    ["(", "\\lfloor", "\\Fst", "\\Snd", "\\Coeffs", "\\Unif", "\\Poly", "\\Fn"].contains t

partial def power : P Expr := do
  let a ← indexed
  if ← accept ["^", "{"] then
    let b ← cmp
    expect ["}"]
    return .pow a b
  return a

partial def indexed : P Expr := do
  let mut a ← atom
  while ← accept ["_", "{"] do
    for i in ← commas low do a := .get a i
    expect ["}"]
  return a

/-- `i < n` -/
partial def bound : P (String × Expr) := do
  let i ← varName
  expect ["<"]
  return (i, ← low)

partial def inParens : P Expr := do
  expect ["("]
  let a ← cmp
  expect [")"]
  return a

partial def atom : P Expr := do
  let t ← peek
  if t.all Char.isDigit && t != "" then return .nat (← next).toNat!
  match t with
  | "(" =>
    expect ["("]
    let a ← cmp
    if ← accept [","] then
      let b ← cmp
      expect [")"]
      return .pair a b
    expect [")"]
    let i ← get
    if (← read).getD i "" == "_" && (← read).getD (i + 3) "" == "<" then
      expect ["_", "{"]
      let bounds ← commas bound
      expect ["}"]
      return bounds.foldr (fun (i, n) e => .family i n e) a
    return a
  | "\\lfloor" =>
    expect [t]
    let a ← product
    expect ["/"]
    let b ← power
    expect ["\\rfloor"]
    return .div a b
  | "\\Fst" => expect [t]; return .fst (← inParens)
  | "\\Snd" => expect [t]; return .snd (← inParens)
  | "\\Coeffs" => expect [t]; return .coeffs (← inParens)
  | "\\Unif" => expect [t]; return .uniform (← inParens)
  | "\\Poly" =>
    expect [t, "_", "{"]
    let q ← cmp
    expect ["}"]
    return .poly q (← inParens)
  | "\\Fn" =>
    let (f, params, args) ← applied cmp
    return .call f params args
  | _ => return .var (← varName)

/-- `\Fn{F}_{params}(args)` -/
partial def applied {α : Type} (p : P α) : P (String × List α × List α) := do
  expect ["\\Fn", "{"]
  let f ← word
  expect ["}"]
  let mut params := []
  if ← accept ["_", "{"] then
    params ← commas p
    expect ["}"]
  expect ["("]
  if ← accept [")"] then return (f, params, [])
  let args ← commas p
  expect [")"]
  return (f, params, args)
end

mutual
partial def type : P Ty := do
  if ← accept ["\\prod", "_", "{"] then
    let (i, n) ← bound
    expect ["}"]
    return .prod i n (← typeFactor)
  let a ← typeFactor
  if ← accept ["\\times"] then return .pair a (← typeFactor) else return a

/-- A type that may be raised to one or more lengths. -/
partial def typeFactor : P Ty := do
  let t ← typeAtom
  unless ← accept ["^", "{"] do return t
  let mut lengths := #[← low]
  while ← accept ["\\times"] do lengths := lengths.push (← low)
  expect ["}"]
  return lengths.foldr .vec t

partial def typeAtom : P Ty := do
  if ← accept ["\\N"] then return .nat
  if ← accept ["\\Z", "_", "{"] then
    let q ← cmp
    expect ["}"]
    return .zmod q
  if ← accept ["\\Z"] then return .int
  if ← accept ["R", "_", "{"] then
    let n ← cmp
    expect [","]
    let q ← cmp
    expect ["}"]
    return .ring n q
  if ← accept ["("] then
    let t ← type
    expect [")"]
    return t
  fail "a type"
end

partial def stmts : P (List Stmt) := do
  let mut out := #[]
  repeat
    if ← accept ["\\For", "{", "$"] then
      let (i, n) ← bound
      expect ["$", "}"]
      let body ← stmts
      expect ["\\EndFor"]
      out := out.push (.loop i n body)
    else if ← accept ["\\If", "{", "$"] then
      let c ← cmp
      expect ["$", "}"]
      let yes ← stmts
      let no ← if ← accept ["\\Else"] then stmts else pure []
      expect ["\\EndIf"]
      out := out.push (.ite c yes no)
    else if ← accept ["\\Note"] then out := out.push (.note (← next))
    else if ← accept ["\\State", "\\Abort"] then out := out.push .abort
    else if ← accept ["\\State", "$"] then
      let x ← varName
      if ← accept ["_", "{"] then
        let i ← low
        expect ["}", "\\gets"]
        out := out.push (.set x i (← cmp))
      else
        expect ["\\gets"]
        out := out.push (.assign x (← cmp))
      expect ["$"]
    else break
  return out.toList

/-- `$x, y \in T$, $z \in U$` -/
def binders : P (List (String × Ty)) := do
  let mut out := #[]
  repeat
    expect ["$"]
    let xs ← commas varName
    expect ["\\in"]
    let t ← type
    expect ["$"]
    out := out ++ xs.map (·, t)
    unless ← accept [","] do break
  return out.toList

/-- One algorithm. Its caption and its `\Input` lines must list the same names. -/
def function : P Fun := do
  expect ["\\begin", "{", "algorithm", "}", "[", "H", "]", "\\caption", "{", "$"]
  let (name, params, inputs) ← applied varName
  expect ["$", "}", "\\begin", "{", "algorithmic", "}", "[", "1", "]"]
  let mut typed := []
  while ← accept ["\\Input"] do typed := typed ++ (← binders)
  unless typed.map (·.1) == params ++ inputs do
    throw s!"{name}: the caption lists {params ++ inputs} but \\Input lists {typed.map (·.1)}"
  let mut requires := #[]
  while ← accept ["\\Where", "$"] do
    requires := requires.push (← cmp)
    expect ["$"]
  expect ["\\Output", "$"]
  let result ← type
  expect ["$"]
  let body ← stmts
  expect ["\\State", "\\Return", "$"]
  let ret ← cmp
  expect ["$", "\\end", "{", "algorithmic", "}", "\\end", "{", "algorithm", "}"]
  return { name, params := typed.take params.length, inputs := typed.drop params.length,
           requires := requires.toList, result, body, ret }

def program : P Program := do
  let mut fs := #[← function]
  while (← get) < (← read).size do fs := fs.push (← function)
  return fs.toList

end Parse

def Program.parse (tex : String) : Except String Program :=
  return (← (Parse.program.run 0).run (Parse.tokenize tex.toList)).1

end AlgoIR

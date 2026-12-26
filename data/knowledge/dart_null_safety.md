# Dart Null Safety

Dart has sound null safety. By default, types are **non-nullable**: a variable of
type `String` can never hold `null`. To allow null, append `?` to the type, e.g.
`String?`.

## Key operators
- `?.` — null-aware access: evaluates to `null` if the receiver is `null`.
- `??` — if-null operator: `a ?? b` returns `b` when `a` is `null`.
- `??=` — assigns only if the variable is currently `null`.
- `!` — null assertion: casts a nullable to non-nullable and throws if it is `null`.

## late
The `late` keyword declares a non-nullable variable that is initialized after its
declaration. Accessing it before assignment throws a runtime error. `late final`
also enables lazy initialization on first use.

## required
In a constructor or function with named parameters, `required` marks a named
parameter that must be provided by the caller.

## Soundness
Because null safety is *sound*, the compiler can guarantee that a non-nullable
variable is never null, which enables smaller, faster compiled output.

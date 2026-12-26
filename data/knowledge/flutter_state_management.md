# State Management in Flutter

Flutter offers several approaches to state management. The right choice depends
on app size and team familiarity.

## setState
`setState` is the built-in, lowest-level approach. It rebuilds a StatefulWidget's
subtree when local, ephemeral state changes. It is ideal for small, self-contained
widgets but does not scale to shared application state.

## Provider
Provider is a wrapper around InheritedWidget that exposes values down the widget
tree and rebuilds listeners when the value changes. It is officially recommended
for dependency injection and simple shared state.

## Bloc and Cubit
The `flutter_bloc` package implements the BLoC (Business Logic Component) pattern.
A **Cubit** exposes methods that emit new states; a **Bloc** maps incoming events
to states. State classes are typically immutable and compared with `Equatable`.
Bloc/Cubit is favored for medium-to-large apps because business logic is testable
in isolation from the UI.

## Riverpod
Riverpod is a rewrite of Provider that removes the dependency on the widget tree,
making providers testable and composable without a BuildContext.

## Choosing
- Ephemeral widget state: `setState`.
- Simple shared state / DI: Provider or Riverpod.
- Complex, testable business logic: Bloc or Cubit.

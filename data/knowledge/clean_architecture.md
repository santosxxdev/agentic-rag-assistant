# Clean Architecture in Flutter

Clean Architecture organizes a Flutter app into concentric layers with a strict
dependency rule: **source-code dependencies point inward only**.

## Layers
1. **Presentation** — widgets and state management (Bloc/Cubit). Depends on the
   domain layer; never on data-source implementation details.
2. **Domain** — pure business logic: entities and use-cases. It has no Flutter or
   package dependencies and sits at the center.
3. **Data** — repositories and data sources (REST, local database). It implements
   interfaces declared by the domain layer.

## The dependency rule
Inner layers must not know about outer layers. The domain layer defines
repository *interfaces*; the data layer provides the *implementations*. This
inversion keeps business logic independent of frameworks and I/O.

## Benefits
- Business logic is unit-testable without a UI or network.
- Data sources (e.g. swapping REST for GraphQL) change without touching the UI.
- Clear boundaries make large codebases easier to navigate.

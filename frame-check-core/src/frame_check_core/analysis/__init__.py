"""
The analysis behind `Checker`, in layers.

`Checker` is one visitor. Its methods are split into a chain of classes, each
building on the ones before it:

    State > ConstantLabels > IndexNames > Evaluation > Conditions > Functions
    > Flow > Assignment > Reads > Checker

A class only calls methods of its own and earlier layers. The exceptions are
declared in the earlier layer: `_call_helper` in `State`, since evaluating a
call of a helper function visits its body, and visiting a body evaluates
expressions, and `_store` in `Flow`, since a loop assigns its target.

The tracked columns of a frame are a superset of the real ones: a column that
isn't tracked is certainly missing, but a tracked one may be too (see
`Tracker.maybe`). Whatever may add a column must be followed, or the frame
must stop being tracked.

The other modules are functions on syntax trees, without any state.
"""

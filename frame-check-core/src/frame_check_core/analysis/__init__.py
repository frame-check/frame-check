"""
The analysis behind `Checker`, in layers.

`Checker` is one visitor. Its methods are split into a chain of classes, each
building on the ones before it:

    State > ConstantLabels > IndexNames > Evaluation > Functions > Flow
    > Assignment > Reads > Checker

A class only calls methods of its own and earlier layers. The exception is
`_call_helper`, declared in `State`: evaluating a call of a helper function
visits its body, and visiting a body evaluates expressions.

The other modules are functions on syntax trees, without any state.
"""

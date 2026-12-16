# A binary sensor under changing offsets

## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
A binary sensor under changing offsets

## ModelAnnotation
Each observation adds a fixed offset to a hidden bit. The evaluator uses absolute error to compare two predictions. All variables carry one scalar value.

## StateSpaceBlock
bit[1,type=float]
reading[1,type=float]
prediction[1,type=float]
error[1,type=float]

## Connections
bit>reading
reading>prediction
prediction>error
bit>error

## InitialParameterization
offset=0

## Equations
reading=observe(bit)
prediction=decide(reading)
error=score(bit,prediction)

## Time
Dynamic
DiscreteTime
ModelTimeHorizon=1

## ActInfOntologyAnnotation
bit=HiddenState
reading=Observation
prediction=Action
error=Outcome

## Footer
Balanced pairs alternate between zero and one.

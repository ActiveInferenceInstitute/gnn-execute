# Asymmetric observation instrument

## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
Asymmetric observation instrument

## ModelAnnotation
A meter with three possible readings measures a two-state system. The state prior is skewed toward the second state. Reading zero has likelihood 0.6 in state zero and 0.1 in state one.

## StateSpaceBlock
s[2,type=float] # Belief over two states
o[3,type=int] # Which of three readings occurred
A[3,2,type=float] # Likelihood rows are readings and columns are states
B[2,2,1,type=float] # Identity transition
C[3,type=float] # Neutral observation preferences
D[2,type=float] # Nonuniform initial probabilities
u[1,type=int] # One control
t[1,type=int] # Discrete time

## Connections
D>s
s-A
A-o
s-B
u>B

## InitialParameterization
A={
  (0.6, 0.1),
  (0.3, 0.2),
  (0.1, 0.7)
}
B={
  ((1.0), (0.0)),
  ((0.0), (1.0))
}
C={(0.0, 0.0, 0.0)}
D={(0.25, 0.75)}

## Time
Time=t
Dynamic
Discrete
ModelTimeHorizon=1

## ActInfOntologyAnnotation
s=HiddenState
o=Observation
A=LikelihoodMatrix
B=TransitionMatrix
C=LogPreferenceVector
D=PriorOverHiddenStates
u=Action
t=Time

## ModelParameters
num_hidden_states: 2
num_obs: 3
num_actions: 1
num_timesteps: 1
b_tensor_order: next_state_previous_state_action

## Footer
A rectangular likelihood fixture for native adapter qualification.

## Signature
Active Inference Institute

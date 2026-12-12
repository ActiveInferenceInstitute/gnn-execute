# Controlled asymmetric observation instrument

## GNNSection
ActInfPOMDP

## GNNVersionAndFlags
GNN v1

## ModelName
Controlled asymmetric observation instrument

## ModelAnnotation
A three-reading meter observes two latent states. A selected control changes the transition between observations. Control zero has next-state-zero probabilities 0.9 and 0.4 given previous states zero and one, respectively. Control one has corresponding probabilities 0.2 and 0.7.

## StateSpaceBlock
s[2,type=float] # Belief over two states
o[3,type=int] # Which of three readings occurred
A[3,2,type=float] # Likelihood rows are readings and columns are states
B[2,2,2,type=float] # Axes are next state, previous state, control
C[3,type=float] # Neutral observation preferences
D[2,type=float] # Nonuniform initial probabilities
u[2,type=int] # Two control choices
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
  ((0.9, 0.2), (0.4, 0.7)),
  ((0.1, 0.8), (0.6, 0.3))
}
C={(0.0, 0.0, 0.0)}
D={(0.25, 0.75)}

## Time
Time=t
Dynamic
Discrete
ModelTimeHorizon=2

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
num_actions: 2
num_timesteps: 2
b_tensor_order: next_state_previous_state_action

## Footer
A rectangular observation and non-symmetric controlled transition fixture.

## Signature
Active Inference Institute

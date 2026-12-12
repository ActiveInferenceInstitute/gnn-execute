# Native filtering over one controlled transition. The first result is frozen
# before the second observation enters the second graph.
Base.find_package("RxInfer") === nothing && (println(stderr, "RxInfer is absent from the Julia project"); exit(69))
using RxInfer

@model function initial_observation(prior, likelihood, reading)
    state ~ Categorical(prior)
    reading ~ DiscreteTransition(state, likelihood)
end

@model function controlled_observation(prior, transition, likelihood, reading)
    previous ~ Categorical(prior)
    state ~ DiscreteTransition(previous, transition)
    reading ~ DiscreteTransition(state, likelihood)
end

messages, states, actions, first_reading, next_reading, action = parse.(Int, split(readline()))
prior = parse.(Float64, split(readline()))
likelihood = zeros(Float64, messages, states)
for row in axes(likelihood, 1)
    likelihood[row, :] = parse.(Float64, split(readline()))
end
transition = zeros(Float64, states, states)
for next_state in axes(transition, 1)
    row = parse.(Float64, split(readline()))
    for previous_state in axes(transition, 2)
        transition[next_state, previous_state] = row[(previous_state - 1) * actions + action + 1]
    end
end

function filter_graph(graph, observation)
    reading = zeros(Float64, messages)
    reading[observation + 1] = 1.0
    result = infer(
        model = graph,
        data = (reading = reading,),
        returnvars = (state = KeepLast(),),
    )
    return probvec(result.posteriors[:state])
end

first = filter_graph(initial_observation(prior = prior, likelihood = likelihood), first_reading)
second = filter_graph(controlled_observation(prior = first, transition = transition, likelihood = likelihood), next_reading)
println("{\"posteriors\":[[", join(first, ","), "],[", join(second, ","), "]],\"runtime\":{\"julia\":\"", VERSION,
        "\",\"RxInfer\":\"", pkgversion(RxInfer), "\"}}")

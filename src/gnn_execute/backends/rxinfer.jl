# Native one-step factor graph. stdin contains dimensions, observation, D and rows of A.
Base.find_package("RxInfer") === nothing && (println(stderr, "RxInfer is absent from the Julia project"); exit(69))
using RxInfer

@model function observation_model(prior, likelihood, reading)
    state ~ Categorical(prior)
    reading ~ DiscreteTransition(state, likelihood)
end

m, n, observation = parse.(Int, split(readline()))
prior = parse.(Float64, split(readline()))
likelihood = zeros(Float64, m, n)
for row in axes(likelihood, 1)
    likelihood[row, :] = parse.(Float64, split(readline()))
end
reading = zeros(Float64, m)
reading[observation + 1] = 1.0
result = infer(
    model = observation_model(prior = prior, likelihood = likelihood),
    data = (reading = reading,),
    returnvars = (state = KeepLast(),),
)
posterior = probvec(result.posteriors[:state])
println("{\"posterior\":[", join(posterior, ","), "],\"runtime\":{\"julia\":\"", VERSION,
        "\",\"RxInfer\":\"", pkgversion(RxInfer), "\"}}")

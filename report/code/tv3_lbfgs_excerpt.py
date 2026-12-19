# Source/scripts/run_official.py: fit() (L60-72) & KAN loop (L144-155)
def closure():
    optimizer.zero_grad()
    loss = (model(data.x_train) - data.y_train).square().mean()
    loss.backward()
    return loss
for step in range(1, steps + 1):
    model.train()
    optimizer.step(closure)
# Sequential KAN grid extension in main()
for index, grid in enumerate(config["grids"]):
    if index:
        model = refine_kan(model, grid, data.x_train)
    fit(model, data, config["steps_per_grid"], config["max_iter"],
        [config["steps_per_grid"]], save_kan)

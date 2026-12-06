        optimizer = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=smoke_max_iter,
            history_size=100,
            tolerance_grad=1e-12,
            tolerance_change=1e-12,
            line_search_fn="strong_wolfe",
        )
        closure_counter = {"evals": 0}

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(smoke_outer_steps):
            def closure() -> torch.Tensor:
                closure_counter["evals"] += 1
                optimizer.zero_grad()
                loss = criterion(model(bundle.x_train), bundle.y_train)
                loss.backward()
                return loss

            optimizer.step(closure)

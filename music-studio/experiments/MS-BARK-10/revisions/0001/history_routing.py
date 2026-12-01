import inspect
import torch

STAGES = frozenset({
    "semantic",
    "coarse",
    "fine"
})

HISTORY_KEYS = frozenset({
    "semantic_prompt",
    "coarse_prompt",
    "fine_prompt"
})

def route_call(
    original,
    stage,
    enabled_stages,
    history,
    audit,
    *args,
    **kwargs
):

    enabled = frozenset(enabled_stages)

    assert stage in STAGES
    assert enabled <= STAGES

    signature = inspect.signature(original)

    assert "history_prompt" in (
        signature.parameters
    )

    bound = signature.bind(
        *args,
        **kwargs
    )

    incoming = bound.arguments.get(
        "history_prompt"
    )

    # The top-level generation invocation must
    # remain unconditioned. Only this adapter
    # may deliver history to individual stages.

    assert incoming is None, (
        f"Unexpected incoming history: {stage}"
    )

    before = {
        key: value
        for key, value in bound.arguments.items()
        if key != "history_prompt"
    }

    selected = stage in enabled

    if selected:

        assert set(history) == HISTORY_KEYS

        for tensor in history.values():

            assert torch.is_tensor(tensor)
            assert tensor.dtype == torch.long

        bound.arguments["history_prompt"] = (
            history
        )

    else:

        bound.arguments["history_prompt"] = None

    after = {
        key: value
        for key, value in bound.arguments.items()
        if key != "history_prompt"
    }

    assert set(before) == set(after)

    assert all(
        before[key] is after[key]
        for key in before
    )

    delivered = bound.arguments[
        "history_prompt"
    ]

    assert (
        delivered is history
        if selected
        else delivered is None
    )

    audit.append({
        "stage": stage,
        "history_enabled": selected,
        "incoming_history_absent": True,
        "nonhistory_arguments_preserved": True,
        "delivered_history_exact": True,
        "history_shapes": (
            {
                key: list(value.shape)
                for key, value in delivered.items()
            }
            if delivered is not None
            else None
        )
    })

    return original(
        *bound.args,
        **bound.kwargs
    )

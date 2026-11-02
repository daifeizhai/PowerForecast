"""Compatibility imports for historical operational/GPU workflows."""
from src.prediction.backends import (MODEL_REGISTRY, FoundationModel, ProfileModel, TreeModel,
                                     finite_history, foundation_forecast_identity)
from src.prediction.backends import restore_model as _restore_model


def restore_model(state):
    if state["kind"] == "tcn":
        from src.forecasting.sequence import SequenceModel
        return SequenceModel.from_state(state)
    if state["kind"] == "node_tcn":
        from src.forecasting.node_sequence import NodeSequenceModel
        return NodeSequenceModel.from_state(state)
    return _restore_model(state)

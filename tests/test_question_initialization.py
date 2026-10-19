from unittest.mock import patch
from mochi.experiments import terrarium_question_initialization as experiment


def test_preserved_loader_never_zeros_parent_word_conditioner():
    sentinel=object()
    with patch.object(experiment,'original_loader',return_value=sentinel) as loader:
        assert experiment.load_preserved({'parent':'fixture'},reset=True) is sentinel
        loader.assert_called_once_with({'parent':'fixture'},reset=False)

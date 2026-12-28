from .BaseTrainingWrapper import BaseTrainingWrapper


class CentralizedTrainingWrapper(BaseTrainingWrapper):
    fullgraph = True

    def __getattr__(self, name):
        return getattr(self._model, name)

    def __getitem__(self, key):
        return self._model[key]

"""Placeholder for mlgiddetect.configuration.Config.

mlgidfly.mlgidBASE_untils.load_config only needs this class to exist and
accept arbitrary attribute assignment; no test in this suite constructs a
real detection config or runs inference.
"""


class Config:
    def __init__(self, config_file=None):
        self.config_file = config_file
        self.MODEL_TYPE = None

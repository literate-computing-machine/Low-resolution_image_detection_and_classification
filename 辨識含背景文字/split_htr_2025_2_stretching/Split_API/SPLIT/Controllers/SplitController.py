from SPLIT.Models.transform import Transformer
from SPLIT.Models.cutting_test import GridSplitPaper
from flask import jsonify
import os

class Split:
    def __init__(self, input_image, HLine=19, VLine=41, girdWidth1=71, girdWidth2=22, girdHeight=71) -> None:
        self.transforms = Transformer(input_image)
        self.image_name = os.path.basename(input_image)
        self.split_paper = GridSplitPaper(HLine, VLine, girdWidth1, girdWidth2, girdHeight)
        pass

    def transforming(self, output_path, image_name):
        trans_result = self.transforms.run(output_path, image_name)
        if trans_result is True:
            return True
        else:
            return jsonify({"error_code": trans_result})

    def splitting(self, input_image, output_path):
        split_result = self.split_paper.split(input_image, output_path)
        return split_result

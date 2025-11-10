#!/usr/bin/env python
# coding: utf-8

import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from . import predictor
from . import evaluator


def _loadTruth(test_file_path, truth_paths):
    truth_table = {}
    if os.path.isfile(truth_paths):
        with open(truth_paths, 'r', encoding='utf-8') as fr:
            truth_tables = fr.read()
        truth_tables = truth_tables.replace(' ', '')
        truth_tables = truth_tables.split('\n')
        truth_table = {}
        for truth in truth_tables:
            if len(truth.split(',')) != 2:
                continue
            key, value = truth.split(',')
            key = ((os.path.join(test_file_path, key)).replace('\\', '/'))
            key = key[1:] if key[0] == '.' else key
            truth_table[key] = value
    return truth_table


def _loadImage(test_path):
    # load image
    paths = []
    for root, dirs, files in os.walk(test_path):
        for name in files:
            image_path = os.path.join(root, name)
            if ('.info' in image_path) or ('jpg' not in image_path and 'png' not in image_path):
                continue
            paths.append(image_path)
    return paths


def predict(mymodel, test_path, class_path, truth_path):
    model = mymodel
    test_file_path = test_path
    test_truth_path = truth_path

    image_paths = _loadImage(test_file_path)
    groundTruths = _loadTruth(test_file_path, test_truth_path)

    # make prediction
    pred = predictor.predictor(model, class_path, image_paths, 5)
    predictions = pred.run()
    # print(predictions)

    # make evaluation
    eval = evaluator.evaluator(groundTruths, predictions)
    evaluations, predictions = eval.run()

    return evaluations, predictions


class MyEnsemble(nn.Module):
    def __init__(self, modelA, modelB, modelC, nb_classes=5716):
        super(MyEnsemble, self).__init__()
        self.modelA = modelA
        self.modelB = modelB
        self.modelC = modelC
        # self.modelD = modelD
        # Remove last linear layer
        self.modelA.classifier = nn.Identity()
        self.modelB.classifier = nn.Identity()
        self.modelC.classifier = nn.Identity()
        # self.modelD.classifier = nn.Identity()

        # Create new classifier
        self.classifier = nn.Linear((3 * 2208), nb_classes)

    def forward(self, x):
        x1 = self.modelA(x.clone())  # clone to make sure x is not changed by inplace methods
        x1 = x1.view(x1.size(0), -1)
        x2 = self.modelB(x)
        x2 = x2.view(x2.size(0), -1)
        x3 = self.modelC(x)
        x3 = x3.view(x3.size(0), -1)
        # x4 = self.modelD(x)
        # x4 = x4.view(x4.size(0), -1)
        x = torch.cat((x1, x2, x3), dim=1)

        x = self.classifier(F.relu(x))
        return x


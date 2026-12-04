
package model_evaluation;

import java.io.BufferedWriter;
import java.io.File;
import java.io.FileWriter;
import java.util.Locale;

import weka.core.Instance;
import weka.core.Instances;
import weka.core.SerializationHelper;

import weka.core.converters.ConverterUtils.DataSource;

import weka.classifiers.trees.J48;
import weka.classifiers.Evaluation;

import weka.filters.Filter;
import weka.filters.supervised.instance.SMOTE;

public class FinalTestEvaluation {
    private static final String TRAIN_PATH =
            "dataset/train.arff";

    private static final String TEST_PATH =
            "dataset/test.arff";

    private static final String MODEL_PATH =
            "models/SMOTE_J48.model";

    private static final String PREDICTION_PATH =
            "results/final_test_predictions.csv";

    private static final String METRICS_PATH =
            "results/final_test_metrics.txt";

    public static void main(String[] args) throws Exception {
        // Load training and test datasets
        Instances trainData = DataSource.read(TRAIN_PATH);
        Instances testData = DataSource.read(TEST_PATH);

        if (trainData == null || trainData.numInstances() == 0) {
            throw new Exception("Training dataset is empty.");
        }

        if (testData == null || testData.numInstances() == 0) {
            throw new Exception("Test dataset is empty.");
        }

        // Set the last attribute as the class
        trainData.setClassIndex(trainData.numAttributes() - 1);
        testData.setClassIndex(testData.numAttributes() - 1);

        if (!trainData.classAttribute().isNominal()
                || !testData.classAttribute().isNominal()) {
            throw new Exception("Class attribute must be nominal.");
        }

        // Check whether training and test headers match
        if (!trainData.equalHeaders(testData)) {
            throw new Exception(
                "Training and test datasets have different headers."
            );
        }

        int yesIndex =
                trainData.classAttribute().indexOfValue("Yes");

        if (yesIndex < 0) {
            throw new Exception("Class value 'Yes' was not found.");
        }

        System.out.println("========================================");
        System.out.println("FINAL INDEPENDENT TEST EVALUATION");
        System.out.println("Model: SMOTE + J48");
        System.out.println("========================================");

        System.out.println("\nOriginal training instances: " + trainData.numInstances());

        System.out.println("Test instances: " + testData.numInstances());

        System.out.println("\nTraining class distribution:");
        printClassDistribution(trainData);

        System.out.println("\nTest class distribution:");
        printClassDistribution(testData);

        // Apply SMOTE ONLY to the training dataset
        SMOTE smote = new SMOTE();

        smote.setPercentage(300.0);
        smote.setNearestNeighbors(5);
        smote.setRandomSeed(1);

        // 0 means automatic minority-class detection in Weka
        smote.setClassValue("0");

        smote.setInputFormat(trainData);

        Instances smoteTrainData = Filter.useFilter(trainData, smote);

        smoteTrainData.setClassIndex(smoteTrainData.numAttributes() - 1);

        System.out.println("\nAfter applying SMOTE:");
        System.out.println("Training instances: " + smoteTrainData.numInstances());

        printClassDistribution(smoteTrainData);

        // Train J48 using the SMOTE training dataset
        J48 model = new J48();

        long startTraining = System.nanoTime();
        model.buildClassifier(smoteTrainData);

        long endTraining = System.nanoTime();
        double trainingTime = (endTraining - startTraining) / 1_000_000.0;

        System.out.println("\nJ48 model trained successfully.");

        // Save the trained model
        createParentDirectory(MODEL_PATH);

        SerializationHelper.write(MODEL_PATH, model);

        System.out.println("Model saved to: " + MODEL_PATH);

        // Evaluate on the untouched test dataset
        Evaluation evaluation = new Evaluation(trainData);

        StringBuilder predictionCSV = new StringBuilder();

        predictionCSV.append("Actual,Predicted,Correct,Probability_Yes\n");

        long startPrediction = System.nanoTime();

        for (int i = 0; i < testData.numInstances(); i++) {
            Instance instance = testData.instance(i);

            // Get class probabilities
            double[] distribution =
                    model.distributionForInstance(instance);

            // Record prediction and update evaluation metrics
            double predictedIndex =
                    evaluation.evaluateModelOnceAndRecordPrediction(
                            distribution, instance
                    );

            String actual = instance.stringValue(testData.classIndex());

            String predicted =
                    testData.classAttribute().value(
                            (int) predictedIndex
                    );

            boolean correct = actual.equals(predicted);

            double probabilityYes = distribution[yesIndex];

            predictionCSV.append(String.format(
                Locale.US,
                "%s,%s,%s,%.6f%n",
                actual,
                predicted,
                correct,
                probabilityYes
            ));
        }

        long endPrediction = System.nanoTime();

        double predictionTime = (endPrediction - startPrediction) / 1_000_000.0;

        // Calculate final evaluation metrics
        double accuracy = evaluation.pctCorrect();
        double precision = evaluation.precision(yesIndex);
        double recall = evaluation.recall(yesIndex);
        double f1 = evaluation.fMeasure(yesIndex);
        double auc = evaluation.areaUnderROC(yesIndex);
        double kappa = evaluation.kappa();

        // Print results
        System.out.println("\n========================================");
        System.out.println("FINAL TEST RESULTS");
        System.out.println("========================================");

        System.out.printf(Locale.US, "Accuracy: %.2f%%%n", accuracy);

        System.out.printf(Locale.US, "Precision (Yes): %.4f%n", precision);

        System.out.printf(Locale.US, "Recall (Yes): %.4f%n", recall);

        System.out.printf(Locale.US, "F1-score (Yes): %.4f%n", f1);

        System.out.printf(Locale.US, "AUC (Yes): %.4f%n", auc);

        System.out.printf(Locale.US, "Kappa: %.4f%n", kappa);

        System.out.printf(Locale.US, "Training time: %.3f ms%n", trainingTime);

        System.out.printf(Locale.US, "Prediction time: %.3f ms%n", predictionTime);

        System.out.println("\nConfusion Matrix:");
        System.out.println(evaluation.toMatrixString());

        // Save prediction results
        createParentDirectory(PREDICTION_PATH);

        try (BufferedWriter writer = new BufferedWriter(
                new FileWriter(PREDICTION_PATH))) {

            writer.write(predictionCSV.toString());
        }

        // Save evaluation summary
        createParentDirectory(METRICS_PATH);

        try (BufferedWriter writer = new BufferedWriter(
                new FileWriter(METRICS_PATH))) {

            writer.write("Final Independent Test Evaluation\n");
            writer.write("Model: SMOTE + J48\n");
            writer.write("Training instances: " + trainData.numInstances() + "\n");
            writer.write("Test instances: " + testData.numInstances() + "\n");

            writer.write(String.format(Locale.US, "Accuracy: %.4f%%%n", accuracy));

            writer.write(String.format(Locale.US, "Precision (Yes): %.4f%n", precision));

            writer.write(String.format(Locale.US, "Recall (Yes): %.4f%n", recall));

            writer.write(String.format(Locale.US, "F1-score (Yes): %.4f%n", f1));

            writer.write(String.format(Locale.US, "AUC (Yes): %.4f%n", auc));

            writer.write(String.format(Locale.US, "Kappa: %.4f%n", kappa));

            writer.write(String.format(Locale.US, "Training time: %.3f ms%n", trainingTime));

            writer.write(String.format(Locale.US, "Prediction time: %.3f ms%n", predictionTime));

            writer.write("\nConfusion Matrix:\n");
            writer.write(evaluation.toMatrixString());
        }

        System.out.println("\nFiles saved successfully:");
        System.out.println("1. " + MODEL_PATH);
        System.out.println("2. " + PREDICTION_PATH);
        System.out.println("3. " + METRICS_PATH);

        System.out.println("\nFinal independent test evaluation completed.");
    }

    // Print class distribution
    private static void printClassDistribution(Instances data) {
        int yesIndex = data.classAttribute().indexOfValue("Yes");

        int noIndex = data.classAttribute().indexOfValue("No");

        int yesCount = 0;
        int noCount = 0;

        for (int i = 0; i < data.numInstances(); i++) {
            int classValue = (int) data.instance(i).classValue();

            if (classValue == yesIndex) {
                yesCount++;
            } else if (classValue == noIndex) {
                noCount++;
            }
        }

        System.out.println("No: " + noCount);
        System.out.println("Yes: " + yesCount);
    }

    // Create parent directory if it does not exist
    private static void createParentDirectory(String filePath) {
        File file = new File(filePath);
        File parent = file.getParentFile();

        if (parent != null && !parent.exists()) {
            parent.mkdirs();
        }
    }
}
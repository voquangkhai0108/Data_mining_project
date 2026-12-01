package implement_model;

import weka.classifiers.trees.J48;
import weka.core.SerializationHelper;

public class LoadModel {
    public static void main(String[] args) {
        // Load and display the J48 model
        try {
            J48 model = (J48)
                SerializationHelper.read(
                    "models/j48.model"
                );

            System.out.println(
                "J48 Model loaded successfully!"
            );

            System.out.println(model);

        } catch (Exception e) {
            e.printStackTrace();
        }

        // Load and display the Naive Bayes model
        try {
            weka.classifiers.bayes.NaiveBayes model = (weka.classifiers.bayes.NaiveBayes)
                SerializationHelper.read(
                    "models/naive_bayes.model"
                );

            System.out.println(
                "Naive Bayes Model loaded successfully!"
            );

            System.out.println(model);

        } catch (Exception e) {
            e.printStackTrace();
        }
    }
}
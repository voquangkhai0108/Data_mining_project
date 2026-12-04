package improve_model;

import weka.core.Instances;
import weka.core.converters.ConverterUtils.DataSource;
import weka.filters.Filter;
import weka.filters.supervised.instance.SMOTE;
import weka.core.converters.ConverterUtils.DataSink;

public class smoteData {
    public static void main(String[] args) throws Exception {
        Instances train = DataSource.read("dataset/train.arff");
        train.setClassIndex(train.numAttributes() - 1);

        SMOTE smote = new SMOTE();
        smote.setPercentage(300.0); // Set the percentage of SMOTE to apply
        smote.setNearestNeighbors(5); // Set the number of nearest neighbors
        smote.setInputFormat(train);

        Instances trainSmote = Filter.useFilter(train, smote);

        // Save the SMOTE-processed dataset
        weka.core.converters.ConverterUtils.DataSink.write("dataset/train_smote.arff", trainSmote);

        System.out.println("Before SMOTE: " + train.numInstances() + " instances");
        System.out.println("Number of class Yes and No before SMOTE:");
        System.out.println("Yes: " + train.attributeStats(train.classIndex()).nominalCounts[train.classAttribute().indexOfValue("Yes")]);
        System.out.println("No: " + train.attributeStats(train.classIndex()).nominalCounts[train.classAttribute().indexOfValue("No")]);
        System.out.println("After SMOTE: " + trainSmote.numInstances() + " instances");
        System.out.println("Number of class Yes and No before SMOTE:");
        System.out.println("Yes: " + trainSmote.attributeStats(trainSmote.classIndex()).nominalCounts[trainSmote.classAttribute().indexOfValue("Yes")]);
        System.out.println("No: " + trainSmote.attributeStats(trainSmote.classIndex()).nominalCounts[trainSmote.classAttribute().indexOfValue("No")]);
    }
}

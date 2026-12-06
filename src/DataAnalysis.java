import weka.core.Attribute;
import weka.core.ContingencyTables;
import weka.core.DenseInstance;
import weka.core.Instances;
import weka.core.Statistics;
import weka.core.Utils;
import weka.core.converters.ArffSaver;

import java.awt.BasicStroke;
import java.awt.Color;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.Stroke;
import java.awt.geom.AffineTransform;
import java.awt.image.BufferedImage;
import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.TreeSet;
import javax.imageio.ImageIO;


public class DataAnalysis {

    static final String[] NUMERIC_COLS = {
            "Age", "Blood Pressure", "Cholesterol Level", "BMI", "Sleep Hours",
            "Triglyceride Level", "Fasting Blood Sugar", "CRP Level", "Homocysteine Level"
    };

    static final String[] CATEGORICAL_COLS = {
            "Gender", "Exercise Habits", "Smoking", "Family Heart Disease", "Diabetes",
            "High Blood Pressure", "Low HDL Cholesterol", "High LDL Cholesterol",
            "Alcohol Consumption", "Stress Level", "Sugar Consumption"
    };

    static final String TARGET_COL = "Heart Disease Status";

    // Color palette for charts
    static final Color COLOR_NO       = new Color(52, 120, 189);   // Steel Blue
    static final Color COLOR_YES      = new Color(214, 69, 65);    // Crimson Red
    static final Color COLOR_ACCENT   = new Color(46, 134, 171);   // Teal Blue
    static final Color COLOR_GRID     = new Color(228, 232, 238);
    static final Color COLOR_AXIS     = new Color(90, 98, 108);
    static final Color COLOR_TEXT     = new Color(33, 37, 41);
    static final Color COLOR_SUBTEXT  = new Color(108, 117, 125);
    static final Color COLOR_BG       = Color.WHITE;
    static final Color COLOR_PANEL_BG = new Color(250, 251, 253);

    public static void main(String[] args) throws Exception {
        System.setProperty("java.awt.headless", "true");

        String csvPath = args.length > 0 ? args[0] : "dataset/cleaned_heart_disease.csv";
        String outDir  = args.length > 1 ? args[1] : "dataset";

        System.out.println("=====================================================");
        System.out.println(" IT160IU - Step 1 (Java): Data Analysis + ARFF Export");
        System.out.println("=====================================================");
        System.out.println("Input CSV  : " + csvPath);
        System.out.println("Output dir : " + outDir);
        System.out.println();

        // ---- 1. Read the cleaned CSV produced by Preprocessing.ipynb ----
        List<String> header = new ArrayList<>();
        List<String[]> rows = readCsv(csvPath, header);
        Map<String, Integer> colIndex = new HashMap<>();
        for (int i = 0; i < header.size(); i++) {
            colIndex.put(header.get(i), i);
        }
        System.out.println("Loaded " + rows.size() + " rows, " + header.size() + " columns");
        System.out.println();

        // ---- 2. Data Analysis ----
        runDataAnalysis(rows, colIndex);

        // ---- 3. Generate EDA Charts (purely read-only on rows; does not alter ARFF data) ----
        String figDir = outDir + File.separator + "figures";
        generateAllCharts(rows, colIndex, figDir);
        System.out.println();

        // ---- 4. Build a Weka Instances object from the raw rows ----
        Instances data = buildInstances(rows, colIndex);

        // ---- 5. Stratified 80/20 train/test split (seed fixed for reproducibility) ----
        Instances[] split = stratifiedSplit80_20(data, 42);
        Instances trainData = split[0];
        Instances testData = split[1];

        System.out.println("---- Train/Test Split (stratified 80/20) ----");
        System.out.println("Train: " + trainData.numInstances() + " instances");
        System.out.println("Test : " + testData.numInstances() + " instances");
        printClassRatio("Full dataset", data);
        printClassRatio("Train set", trainData);
        printClassRatio("Test set", testData);
        System.out.println();

        // ---- 6. Export ARFF ----
        new File(outDir).mkdirs();
        saveArff(data, "heart_disease_full", outDir + File.separator + "cleaned_heart_disease.arff");
        saveArff(trainData, "heart_disease_train", outDir + File.separator + "train.arff");
        saveArff(testData, "heart_disease_test", outDir + File.separator + "test.arff");
    }

    // =================================================================
    // CSV reading
    // =================================================================
    static List<String[]> readCsv(String path, List<String> headerOut) throws IOException {
        List<String[]> rows = new ArrayList<>();
        try (BufferedReader br = new BufferedReader(new FileReader(path))) {
            String line = br.readLine();
            if (line == null) {
                throw new IOException("Empty CSV file: " + path);
            }
            headerOut.addAll(Arrays.asList(line.split(",", -1)));
            while ((line = br.readLine()) != null) {
                if (line.isEmpty()) continue;
                rows.add(line.split(",", -1));
            }
        }
        return rows;
    }

    // =================================================================
    // Data Analysis
    // =================================================================
    static void runDataAnalysis(List<String[]> rows, Map<String, Integer> colIndex) {
        int n = rows.size();
        int targetIdx = colIndex.get(TARGET_COL);

        double[] targetBin = new double[n];
        int yesCount = 0;
        for (int i = 0; i < n; i++) {
            boolean isYes = rows.get(i)[targetIdx].trim().equalsIgnoreCase("Yes");
            targetBin[i] = isYes ? 1.0 : 0.0;
            if (isYes) yesCount++;
        }

        System.out.println("---- 1. Target Variable Distribution ----");
        System.out.printf(Locale.US, "No  : %d (%.2f%%)%n", n - yesCount, 100.0 * (n - yesCount) / n);
        System.out.printf(Locale.US, "Yes : %d (%.2f%%)%n", yesCount, 100.0 * yesCount / n);
        System.out.println();

        Map<String, double[]> numericValues = new LinkedHashMap<>();
        for (String col : NUMERIC_COLS) {
            double[] values = new double[n];
            int idx = colIndex.get(col);
            for (int i = 0; i < n; i++) {
                values[i] = Double.parseDouble(rows.get(i)[idx]);
            }
            numericValues.put(col, values);
        }

        System.out.println("---- 2. Descriptive Statistics - Numeric Attributes (overall) ----");
        System.out.printf(Locale.US, "%-22s %6s %10s %10s %10s %10s %10s %10s %10s%n",
                "Attribute", "n", "Mean", "Std", "Min", "Q1", "Median", "Q3", "Max");
        for (String col : NUMERIC_COLS) {
            double[] stats = descriptiveStats(numericValues.get(col));
            System.out.printf(Locale.US, "%-22s %6.0f %10.3f %10.3f %10.3f %10.3f %10.3f %10.3f %10.3f%n",
                    col, stats[0], stats[1], stats[2], stats[3], stats[4], stats[5], stats[6], stats[7]);
        }
        System.out.println();

        System.out.println("---- 3. Descriptive Statistics - Numeric Attributes by Target Class ----");
        System.out.printf(Locale.US, "%-22s %12s %12s %12s %12s %14s%n",
                "Attribute", "Mean(No)", "Std(No)", "Mean(Yes)", "Std(Yes)", "Diff(Yes-No)");
        for (String col : NUMERIC_COLS) {
            double[] values = numericValues.get(col);
            double[] noValues = new double[n - yesCount];
            double[] yesValues = new double[yesCount];
            int ni = 0, yi = 0;
            for (int i = 0; i < n; i++) {
                if (targetBin[i] == 1.0) {
                    yesValues[yi++] = values[i];
                } else {
                    noValues[ni++] = values[i];
                }
            }
            double meanNo = Utils.mean(noValues);
            double stdNo = Math.sqrt(Utils.variance(noValues));
            double meanYes = Utils.mean(yesValues);
            double stdYes = Math.sqrt(Utils.variance(yesValues));
            System.out.printf(Locale.US, "%-22s %12.3f %12.3f %12.3f %12.3f %+14.3f%n",
                    col, meanNo, stdNo, meanYes, stdYes, meanYes - meanNo);
        }
        System.out.println();

        System.out.println("---- 4. Frequency Table - Categorical Attributes ----");
        System.out.println("(Count and % of total n, plus % Yes within each category)");
        for (String col : CATEGORICAL_COLS) {
            int idx = colIndex.get(col);
            LinkedHashMap<String, int[]> freqTable = new LinkedHashMap<>();
            for (int i = 0; i < n; i++) {
                String category = rows.get(i)[idx];
                int[] counts = freqTable.computeIfAbsent(category, k -> new int[2]);
                if (targetBin[i] == 1.0) {
                    counts[1]++;
                } else {
                    counts[0]++;
                }
            }
            System.out.println(col + ":");
            System.out.printf(Locale.US, "  %-15s %8s %10s %10s%n", "Category", "Count", "% of n", "% Yes");
            List<String> cats = new ArrayList<>(freqTable.keySet());
            Collections.sort(cats);
            for (String cat : cats) {
                int[] counts = freqTable.get(cat);
                int total = counts[0] + counts[1];
                double pctOfN = 100.0 * total / n;
                double pctYes = 100.0 * counts[1] / total;
                System.out.printf(Locale.US, "  %-15s %8d %9.2f%% %9.2f%%%n", cat, total, pctOfN, pctYes);
            }
        }
        System.out.println();

        System.out.println("---- 5. Near-Constant / Highly Imbalanced Categorical Attributes ----");
        System.out.println("(An attribute dominated by a single value carries little information for a classifier)");
        for (String col : CATEGORICAL_COLS) {
            int idx = colIndex.get(col);
            Map<String, Integer> counts = new LinkedHashMap<>();
            for (String[] row : rows) {
                counts.merge(row[idx], 1, Integer::sum);
            }
            String topCategory = null;
            int topCount = 0;
            for (Map.Entry<String, Integer> e : counts.entrySet()) {
                if (e.getValue() > topCount) {
                    topCount = e.getValue();
                    topCategory = e.getKey();
                }
            }
            double topShare = 100.0 * topCount / n;
            String flag = topShare > 95.0 ? "  <-- near-constant, consider dropping" : "";
            System.out.printf(Locale.US, "%-22s top category = %-10s (%.2f%% of data)%s%n",
                    col, topCategory, topShare, flag);
        }
        System.out.println();

        System.out.println("---- 6. Outlier Detection (IQR rule) on Numeric Attributes ----");
        for (String col : NUMERIC_COLS) {
            int nOutliers = countOutliersIQR(numericValues.get(col));
            System.out.printf(Locale.US, "%-22s outliers = %d (%.2f%%)%n",
                    col, nOutliers, 100.0 * nOutliers / n);
        }
        System.out.println();

        System.out.println("---- 7. Multicollinearity Check - Full Correlation Matrix (numeric attributes) ----");
        String[] numCols = NUMERIC_COLS;
        int m = numCols.length;
        double[][] corrMatrix = new double[m][m];
        for (int a = 0; a < m; a++) {
            for (int b = 0; b < m; b++) {
                corrMatrix[a][b] = (a == b) ? 1.0
                        : Utils.correlation(numericValues.get(numCols[a]), numericValues.get(numCols[b]), n);
            }
        }
        StringBuilder header = new StringBuilder(String.format(Locale.US, "%-22s", ""));
        for (String col : numCols) {
            String shortName = col.length() > 8 ? col.substring(0, 8) : col;
            header.append(String.format(Locale.US, "%9s", shortName));
        }
        System.out.println(header);
        for (int a = 0; a < m; a++) {
            StringBuilder rowLine = new StringBuilder(String.format(Locale.US, "%-22s", numCols[a]));
            for (int b = 0; b < m; b++) {
                rowLine.append(String.format(Locale.US, "%9.3f", corrMatrix[a][b]));
            }
            System.out.println(rowLine);
        }
        System.out.println();

        double maxAbsCorr = 0.0;
        String maxPair = "";
        for (int a = 0; a < m; a++) {
            for (int b = a + 1; b < m; b++) {
                if (Math.abs(corrMatrix[a][b]) > maxAbsCorr) {
                    maxAbsCorr = Math.abs(corrMatrix[a][b]);
                    maxPair = numCols[a] + " vs " + numCols[b];
                }
            }
        }
        System.out.printf(Locale.US, "Max pairwise |correlation| among numeric attributes: %.4f  (%s)%n",
                maxAbsCorr, maxPair);
        System.out.println();

        System.out.println("---- 8. Numeric Attributes vs. Target (correlation + t-test) ----");
        System.out.printf(Locale.US, "%-22s %10s %10s %10s%n", "Attribute", "r", "t", "p-value");
        for (String col : NUMERIC_COLS) {
            double[] values = numericValues.get(col);
            double r = Utils.correlation(values, targetBin, n);
            int df = n - 2;
            double denom = Math.max(1e-12, 1 - r * r);
            double tStat = r * Math.sqrt(df / denom);
            double pValue = Statistics.FProbability(tStat * tStat, 1, df);
            System.out.printf(Locale.US, "%-22s %+10.4f %+10.3f %10.4f%s%n",
                    col, r, tStat, pValue, pValue < 0.05 ? "  *" : "");
        }
        System.out.println("(* p < 0.05)");
        System.out.println();

        System.out.println("---- 9. Categorical Attributes vs. Target (Chi-square test) ----");
        System.out.printf(Locale.US, "%-22s %10s %6s %10s%n", "Attribute", "chi2", "df", "p-value");
        for (String col : CATEGORICAL_COLS) {
            int idx = colIndex.get(col);
            LinkedHashMap<String, int[]> table = new LinkedHashMap<>();
            for (int i = 0; i < n; i++) {
                String category = rows.get(i)[idx];
                int[] counts = table.computeIfAbsent(category, k -> new int[2]);
                if (targetBin[i] == 1.0) {
                    counts[1]++;
                } else {
                    counts[0]++;
                }
            }
            double[][] matrix = new double[table.size()][2];
            int r = 0;
            for (int[] counts : table.values()) {
                matrix[r][0] = counts[0];
                matrix[r][1] = counts[1];
                r++;
            }
            double chi2 = ContingencyTables.chiSquared(matrix, false);
            int df = (table.size() - 1) * (2 - 1);
            double pValue = Statistics.chiSquaredProbability(chi2, df);
            System.out.printf(Locale.US, "%-22s %10.3f %6d %10.4f%s%n",
                    col, chi2, df, pValue, pValue < 0.05 ? "  *" : "");
        }
        System.out.println("(* p < 0.05)");
        System.out.println();
    }

    // =================================================================
    // Visualization Suite (Pure Java 2D -> PNG files)
    // =================================================================
    static void generateAllCharts(List<String[]> rows, Map<String, Integer> colIndex, String figDir) throws IOException {
        new File(figDir).mkdirs();
        System.out.println("---- Generating EDA Visualizations (" + figDir + ") ----");

        int n = rows.size();
        int targetIdx = colIndex.get(TARGET_COL);
        boolean[] isYesArr = new boolean[n];
        int yesCount = 0;
        for (int i = 0; i < n; i++) {
            isYesArr[i] = rows.get(i)[targetIdx].trim().equalsIgnoreCase("Yes");
            if (isYesArr[i]) yesCount++;
        }
        int noCount = n - yesCount;

        Map<String, double[]> numericValues = new LinkedHashMap<>();
        for (String col : NUMERIC_COLS) {
            double[] values = new double[n];
            int idx = colIndex.get(col);
            for (int i = 0; i < n; i++) {
                values[i] = Double.parseDouble(rows.get(i)[idx]);
            }
            numericValues.put(col, values);
        }

        plotTargetDistribution(noCount, yesCount, figDir + File.separator + "1_target_distribution.png");
        plotNumericHistograms(numericValues, figDir + File.separator + "2_numeric_histograms.png");
        plotNumericBoxplotsByTarget(numericValues, isYesArr, noCount, yesCount,
                figDir + File.separator + "3_numeric_boxplots_by_target.png");
        plotCorrelationHeatmap(numericValues, n, figDir + File.separator + "4_correlation_heatmap.png");
        plotCategoricalTargetRate(rows, colIndex, isYesArr, yesCount,
                figDir + File.separator + "5_categorical_target_rate.png");
    }

    static Graphics2D createCanvas(BufferedImage img) {
        Graphics2D g2 = img.createGraphics();
        g2.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g2.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
        g2.setRenderingHint(RenderingHints.KEY_RENDERING, RenderingHints.VALUE_RENDER_QUALITY);
        g2.setColor(COLOR_BG);
        g2.fillRect(0, 0, img.getWidth(), img.getHeight());
        return g2;
    }

    static void drawCenteredString(Graphics2D g2, String text, int centerX, int y) {
        FontMetrics fm = g2.getFontMetrics();
        g2.drawString(text, centerX - fm.stringWidth(text) / 2, y);
    }

    static void drawRotatedYLabel(Graphics2D g2, String text, int x, int centerY) {
        AffineTransform orig = g2.getTransform();
        g2.translate(x, centerY);
        g2.rotate(-Math.PI / 2.0);
        FontMetrics fm = g2.getFontMetrics();
        g2.drawString(text, -fm.stringWidth(text) / 2, 0);
        g2.setTransform(orig);
    }

    /** Chart 1: Target Variable Distribution Bar Chart */
    static void plotTargetDistribution(int noCount, int yesCount, String outPath) throws IOException {
        int width = 800, height = 540;
        BufferedImage img = new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);
        Graphics2D g2 = createCanvas(img);

        int total = noCount + yesCount;
        g2.setColor(COLOR_TEXT);
        g2.setFont(new Font("SansSerif", Font.BOLD, 20));
        drawCenteredString(g2, "Heart Disease Status (Target Distribution)", width / 2, 42);

        g2.setColor(COLOR_SUBTEXT);
        g2.setFont(new Font("SansSerif", Font.PLAIN, 13));
        drawCenteredString(g2, String.format(Locale.US, "Total cleaned records: n = %,d", total), width / 2, 65);

        int left = 110, right = width - 70, top = 95, bottom = height - 85;
        int plotW = right - left, plotH = bottom - top;

        g2.setColor(COLOR_PANEL_BG);
        g2.fillRect(left, top, plotW, plotH);

        int maxCount = Math.max(noCount, yesCount);
        int yMax = ((int) Math.ceil(maxCount * 1.18 / 1000.0)) * 1000;
        if (yMax <= 0) yMax = Math.max(10, (int) Math.ceil(maxCount * 1.2));

        // Horizontal grid & Y ticks
        int ticks = 5;
        g2.setFont(new Font("SansSerif", Font.PLAIN, 12));
        for (int i = 0; i <= ticks; i++) {
            int val = (int) Math.round((double) yMax * i / ticks);
            int y = bottom - (int) Math.round((double) plotH * i / ticks);
            g2.setColor(COLOR_GRID);
            g2.drawLine(left, y, right, y);
            g2.setColor(COLOR_SUBTEXT);
            String label = String.format(Locale.US, "%,d", val);
            FontMetrics fm = g2.getFontMetrics();
            g2.drawString(label, left - fm.stringWidth(label) - 10, y + 4);
        }

        // Axes
        g2.setColor(COLOR_AXIS);
        g2.setStroke(new BasicStroke(1.5f));
        g2.drawLine(left, top, left, bottom);
        g2.drawLine(left, bottom, right, bottom);

        drawRotatedYLabel(g2, "Number of Instances", 32, (top + bottom) / 2);

        // Bars
        String[] labels = {"No (Healthy)", "Yes (Heart Disease)"};
        int[] counts = {noCount, yesCount};
        Color[] colors = {COLOR_NO, COLOR_YES};
        int barW = 130;

        for (int i = 0; i < 2; i++) {
            int centerX = left + plotW * (2 * i + 1) / 4;
            int barH = (int) Math.round((double) counts[i] / yMax * plotH);
            int barX = centerX - barW / 2;
            int barY = bottom - barH;

            g2.setColor(colors[i]);
            g2.fillRoundRect(barX, barY, barW, barH, 8, 8);
            g2.fillRect(barX, barY + Math.min(8, barH), barW, Math.max(0, barH - 8));

            g2.setColor(COLOR_TEXT);
            g2.setFont(new Font("SansSerif", Font.BOLD, 14));
            String valLabel = String.format(Locale.US, "%,d (%.2f%%)", counts[i], 100.0 * counts[i] / total);
            drawCenteredString(g2, valLabel, centerX, barY - 10);

            g2.setFont(new Font("SansSerif", Font.BOLD, 14));
            drawCenteredString(g2, labels[i], centerX, bottom + 28);
        }

        g2.dispose();
        ImageIO.write(img, "PNG", new File(outPath));
        System.out.println("Saved chart: " + outPath);
    }

    /** Chart 2: 3x3 Grid of Histograms for Numeric Attributes */
    static void plotNumericHistograms(Map<String, double[]> numericValues, String outPath) throws IOException {
        int cols = 3, rowsGrid = 3;
        int width = 1500, height = 1120;
        BufferedImage img = new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);
        Graphics2D g2 = createCanvas(img);

        g2.setColor(COLOR_TEXT);
        g2.setFont(new Font("SansSerif", Font.BOLD, 22));
        drawCenteredString(g2, "Distribution of Numeric Attributes (Histograms)", width / 2, 38);

        g2.setColor(COLOR_SUBTEXT);
        g2.setFont(new Font("SansSerif", Font.PLAIN, 13));
        drawCenteredString(g2, "Solid red line = Mean   |   Dashed dark line = Median", width / 2, 60);

        int marginX = 45, marginTop = 80, marginBottom = 35;
        int cellW = (width - 2 * marginX) / cols;
        int cellH = (height - marginTop - marginBottom) / rowsGrid;
        int numBins = 16;

        Stroke solidRed = new BasicStroke(1.8f);
        Stroke dashedMed = new BasicStroke(1.8f, BasicStroke.CAP_BUTT, BasicStroke.JOIN_BEVEL, 0, new float[]{5f, 4f}, 0);

        for (int idx = 0; idx < NUMERIC_COLS.length; idx++) {
            String colName = NUMERIC_COLS[idx];
            double[] vals = numericValues.get(colName);
            double[] stats = descriptiveStats(vals);
            double mean = stats[1], min = stats[3], median = stats[5], max = stats[7];
            if (max == min) max = min + 1.0;

            int[] counts = new int[numBins];
            int maxBin = 0;
            for (double v : vals) {
                int b = (int) ((v - min) / (max - min) * numBins);
                if (b >= numBins) b = numBins - 1;
                if (b < 0) b = 0;
                counts[b]++;
                if (counts[b] > maxBin) maxBin = counts[b];
            }
            int yMax = (int) Math.ceil(maxBin * 1.15);
            if (yMax == 0) yMax = 10;

            int r = idx / cols, c = idx % cols;
            int x0 = marginX + c * cellW;
            int y0 = marginTop + r * cellH;
            int pLeft = x0 + 55, pRight = x0 + cellW - 22, pTop = y0 + 36, pBottom = y0 + cellH - 42;
            int pW = pRight - pLeft, pH = pBottom - pTop;

            g2.setColor(COLOR_PANEL_BG);
            g2.fillRect(pLeft, pTop, pW, pH);

            // Title
            g2.setColor(COLOR_TEXT);
            g2.setFont(new Font("SansSerif", Font.BOLD, 14));
            drawCenteredString(g2, colName, (pLeft + pRight) / 2, pTop - 10);

            // Grid lines
            g2.setFont(new Font("SansSerif", Font.PLAIN, 10));
            for (int t = 0; t <= 4; t++) {
                int y = pBottom - (int) Math.round((double) pH * t / 4);
                g2.setColor(COLOR_GRID);
                g2.drawLine(pLeft, y, pRight, y);
                g2.setColor(COLOR_SUBTEXT);
                String yLbl = String.valueOf((int) Math.round((double) yMax * t / 4));
                FontMetrics fm = g2.getFontMetrics();
                g2.drawString(yLbl, pLeft - fm.stringWidth(yLbl) - 5, y + 4);
            }

            // Bars
            double binW = (double) pW / numBins;
            for (int b = 0; b < numBins; b++) {
                int bx = pLeft + (int) Math.round(b * binW);
                int bw = Math.max(1, (int) Math.round((b + 1) * binW) - (int) Math.round(b * binW) - 1);
                int bh = (int) Math.round((double) counts[b] / yMax * pH);
                g2.setColor(COLOR_ACCENT);
                g2.fillRect(bx, pBottom - bh, bw, bh);
            }

            // Mean & Median lines
            Stroke oldStroke = g2.getStroke();
            int meanX = pLeft + (int) Math.round((mean - min) / (max - min) * pW);
            g2.setColor(COLOR_YES);
            g2.setStroke(solidRed);
            g2.drawLine(meanX, pTop, meanX, pBottom);

            int medX = pLeft + (int) Math.round((median - min) / (max - min) * pW);
            g2.setColor(new Color(30, 30, 30));
            g2.setStroke(dashedMed);
            g2.drawLine(medX, pTop, medX, pBottom);
            g2.setStroke(oldStroke);

            // Axes & X ticks
            g2.setColor(COLOR_AXIS);
            g2.drawLine(pLeft, pTop, pLeft, pBottom);
            g2.drawLine(pLeft, pBottom, pRight, pBottom);

            g2.setColor(COLOR_SUBTEXT);
            g2.setFont(new Font("SansSerif", Font.PLAIN, 10));
            for (int t = 0; t <= 4; t++) {
                double val = min + (max - min) * t / 4.0;
                int tx = pLeft + (int) Math.round((double) pW * t / 4.0);
                drawCenteredString(g2, String.format(Locale.US, "%.1f", val), tx, pBottom + 15);
            }
        }

        g2.dispose();
        ImageIO.write(img, "PNG", new File(outPath));
        System.out.println("Saved chart: " + outPath);
    }

    /** Chart 3: 3x3 Grid of Side-by-Side Boxplots (No vs Yes) */
    static void plotNumericBoxplotsByTarget(Map<String, double[]> numericValues, boolean[] isYesArr,
                                            int noCount, int yesCount, String outPath) throws IOException {
        int cols = 3, rowsGrid = 3;
        int width = 1500, height = 1120;
        BufferedImage img = new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);
        Graphics2D g2 = createCanvas(img);

        g2.setColor(COLOR_TEXT);
        g2.setFont(new Font("SansSerif", Font.BOLD, 22));
        drawCenteredString(g2, "Numeric Attributes by Heart Disease Status (Boxplots & IQR Outliers)", width / 2, 38);

        g2.setColor(COLOR_SUBTEXT);
        g2.setFont(new Font("SansSerif", Font.PLAIN, 13));
        drawCenteredString(g2, "Blue = No (Healthy)   |   Red = Yes (Heart Disease)   |   Dots = Outliers beyond 1.5 x IQR",
                width / 2, 60);

        int marginX = 45, marginTop = 80, marginBottom = 35;
        int cellW = (width - 2 * marginX) / cols;
        int cellH = (height - marginTop - marginBottom) / rowsGrid;

        for (int idx = 0; idx < NUMERIC_COLS.length; idx++) {
            String colName = NUMERIC_COLS[idx];
            double[] allVals = numericValues.get(colName);
            double[] noVals = new double[noCount];
            double[] yesVals = new double[yesCount];
            int ni = 0, yi = 0;
            double min = Double.POSITIVE_INFINITY, max = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < allVals.length; i++) {
                double v = allVals[i];
                if (v < min) min = v;
                if (v > max) max = v;
                if (isYesArr[i]) yesVals[yi++] = v;
                else noVals[ni++] = v;
            }
            if (max == min) max = min + 1.0;
            double pad = (max - min) * 0.08;
            double yMin = min - pad, yMax = max + pad;

            int r = idx / cols, c = idx % cols;
            int x0 = marginX + c * cellW;
            int y0 = marginTop + r * cellH;
            int pLeft = x0 + 60, pRight = x0 + cellW - 22, pTop = y0 + 36, pBottom = y0 + cellH - 42;
            int pW = pRight - pLeft, pH = pBottom - pTop;

            g2.setColor(COLOR_PANEL_BG);
            g2.fillRect(pLeft, pTop, pW, pH);

            g2.setColor(COLOR_TEXT);
            g2.setFont(new Font("SansSerif", Font.BOLD, 14));
            drawCenteredString(g2, colName, (pLeft + pRight) / 2, pTop - 10);

            // Horizontal grid
            g2.setFont(new Font("SansSerif", Font.PLAIN, 10));
            for (int t = 0; t <= 4; t++) {
                double val = yMin + (yMax - yMin) * t / 4.0;
                int y = pBottom - (int) Math.round((double) pH * t / 4.0);
                g2.setColor(COLOR_GRID);
                g2.drawLine(pLeft, y, pRight, y);
                g2.setColor(COLOR_SUBTEXT);
                String lbl = String.format(Locale.US, "%.1f", val);
                FontMetrics fm = g2.getFontMetrics();
                g2.drawString(lbl, pLeft - fm.stringWidth(lbl) - 6, y + 4);
            }

            // Draw two boxplots: No and Yes
            drawSingleBoxplot(g2, noVals, pLeft + pW / 3, 54, pTop, pBottom, yMin, yMax, COLOR_NO);
            drawSingleBoxplot(g2, yesVals, pLeft + 2 * pW / 3, 54, pTop, pBottom, yMin, yMax, COLOR_YES);

            // Axes & X labels
            g2.setColor(COLOR_AXIS);
            g2.drawLine(pLeft, pTop, pLeft, pBottom);
            g2.drawLine(pLeft, pBottom, pRight, pBottom);

            g2.setColor(COLOR_TEXT);
            g2.setFont(new Font("SansSerif", Font.BOLD, 12));
            drawCenteredString(g2, "No", pLeft + pW / 3, pBottom + 18);
            drawCenteredString(g2, "Yes", pLeft + 2 * pW / 3, pBottom + 18);
        }

        g2.dispose();
        ImageIO.write(img, "PNG", new File(outPath));
        System.out.println("Saved chart: " + outPath);
    }

    static void drawSingleBoxplot(Graphics2D g2, double[] values, int centerX, int boxW,
                                  int pTop, int pBottom, double yMin, double yMax, Color color) {
        if (values.length == 0) return;
        double[] sorted = values.clone();
        Arrays.sort(sorted);
        double q1 = percentile(sorted, 0.25);
        double med = percentile(sorted, 0.50);
        double q3 = percentile(sorted, 0.75);
        double iqr = q3 - q1;
        double lowFence = q1 - 1.5 * iqr;
        double highFence = q3 + 1.5 * iqr;

        double whiskerLow = q1;
        for (double v : sorted) {
            if (v >= lowFence) {
                whiskerLow = v;
                break;
            }
        }
        double whiskerHigh = q3;
        for (int i = sorted.length - 1; i >= 0; i--) {
            if (sorted[i] <= highFence) {
                whiskerHigh = sorted[i];
                break;
            }
        }

        int pH = pBottom - pTop;
        int yQ1 = pBottom - (int) Math.round((q1 - yMin) / (yMax - yMin) * pH);
        int yMed = pBottom - (int) Math.round((med - yMin) / (yMax - yMin) * pH);
        int yQ3 = pBottom - (int) Math.round((q3 - yMin) / (yMax - yMin) * pH);
        int yWLow = pBottom - (int) Math.round((whiskerLow - yMin) / (yMax - yMin) * pH);
        int yWHigh = pBottom - (int) Math.round((whiskerHigh - yMin) / (yMax - yMin) * pH);

        Stroke oldStroke = g2.getStroke();
        g2.setStroke(new BasicStroke(1.6f));
        g2.setColor(COLOR_TEXT);

        // Whiskers
        g2.drawLine(centerX, yQ3, centerX, yWHigh);
        g2.drawLine(centerX, yQ1, centerX, yWLow);
        int capW = boxW / 2;
        g2.drawLine(centerX - capW / 2, yWHigh, centerX + capW / 2, yWHigh);
        g2.drawLine(centerX - capW / 2, yWLow, centerX + capW / 2, yWLow);

        // Box
        int boxTop = Math.min(yQ3, yQ1);
        int boxH = Math.max(2, Math.abs(yQ1 - yQ3));
        g2.setColor(new Color(color.getRed(), color.getGreen(), color.getBlue(), 165));
        g2.fillRect(centerX - boxW / 2, boxTop, boxW, boxH);
        g2.setColor(color.darker());
        g2.drawRect(centerX - boxW / 2, boxTop, boxW, boxH);

        // Median line
        g2.setColor(COLOR_TEXT);
        g2.setStroke(new BasicStroke(2.2f));
        g2.drawLine(centerX - boxW / 2, yMed, centerX + boxW / 2, yMed);

        // Outliers
        g2.setColor(new Color(color.getRed(), color.getGreen(), color.getBlue(), 190));
        for (double v : sorted) {
            if (v < lowFence || v > highFence) {
                int yOut = pBottom - (int) Math.round((v - yMin) / (yMax - yMin) * pH);
                g2.fillOval(centerX - 3, yOut - 3, 6, 6);
            }
        }
        g2.setStroke(oldStroke);
    }

    /** Chart 4: Correlation Matrix Heatmap */
    static void plotCorrelationHeatmap(Map<String, double[]> numericValues, int n, String outPath) throws IOException {
        int m = NUMERIC_COLS.length;
        double[][] corr = new double[m][m];
        for (int a = 0; a < m; a++) {
            for (int b = 0; b < m; b++) {
                corr[a][b] = (a == b) ? 1.0
                        : Utils.correlation(numericValues.get(NUMERIC_COLS[a]), numericValues.get(NUMERIC_COLS[b]), n);
            }
        }

        int width = 1120, height = 940;
        BufferedImage img = new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);
        Graphics2D g2 = createCanvas(img);

        g2.setColor(COLOR_TEXT);
        g2.setFont(new Font("SansSerif", Font.BOLD, 21));
        drawCenteredString(g2, "Pearson Correlation Matrix (Numeric Attributes)", width / 2, 40);

        g2.setColor(COLOR_SUBTEXT);
        g2.setFont(new Font("SansSerif", Font.PLAIN, 13));
        drawCenteredString(g2, "Multicollinearity check across all 9 continuous features (-1.0 to +1.0)", width / 2, 62);

        int gridLeft = 210, gridTop = 95, cellSize = 74;
        int gridW = m * cellSize, gridH = m * cellSize;

        for (int r = 0; r < m; r++) {
            for (int c = 0; c < m; c++) {
                double val = corr[r][c];
                Color cellColor = correlationColor(val);
                int cx = gridLeft + c * cellSize;
                int cy = gridTop + r * cellSize;

                g2.setColor(cellColor);
                g2.fillRect(cx, cy, cellSize, cellSize);
                g2.setColor(Color.WHITE);
                g2.drawRect(cx, cy, cellSize, cellSize);

                g2.setColor(Math.abs(val) > 0.55 ? Color.WHITE : COLOR_TEXT);
                g2.setFont(new Font("SansSerif", r == c ? Font.BOLD : Font.PLAIN, 13));
                drawCenteredString(g2, String.format(Locale.US, "%.2f", val), cx + cellSize / 2, cy + cellSize / 2 + 5);
            }

            // Y-axis row label
            g2.setColor(COLOR_TEXT);
            g2.setFont(new Font("SansSerif", Font.BOLD, 12));
            FontMetrics fm = g2.getFontMetrics();
            String rowLbl = NUMERIC_COLS[r];
            g2.drawString(rowLbl, gridLeft - fm.stringWidth(rowLbl) - 12, gridTop + r * cellSize + cellSize / 2 + 4);
        }

        // X-axis rotated labels
        g2.setColor(COLOR_TEXT);
        g2.setFont(new Font("SansSerif", Font.BOLD, 12));
        for (int c = 0; c < m; c++) {
            int cx = gridLeft + c * cellSize + cellSize / 2;
            int cy = gridTop + gridH + 14;
            AffineTransform orig = g2.getTransform();
            g2.translate(cx, cy);
            g2.rotate(Math.toRadians(35));
            g2.drawString(NUMERIC_COLS[c], 0, 0);
            g2.setTransform(orig);
        }

        // Colorbar legend on the right
        int barX = gridLeft + gridW + 45;
        int barY = gridTop;
        int barW = 26;
        int barH = gridH;
        for (int py = 0; py < barH; py++) {
            double v = 1.0 - 2.0 * py / (barH - 1);
            g2.setColor(correlationColor(v));
            g2.fillRect(barX, barY + py, barW, 1);
        }
        g2.setColor(COLOR_AXIS);
        g2.drawRect(barX, barY, barW, barH);

        g2.setFont(new Font("SansSerif", Font.PLAIN, 12));
        g2.setColor(COLOR_TEXT);
        double[] legendTicks = {1.0, 0.5, 0.0, -0.5, -1.0};
        for (double lt : legendTicks) {
            int ly = barY + (int) Math.round((1.0 - lt) / 2.0 * barH);
            g2.drawLine(barX + barW, ly, barX + barW + 5, ly);
            g2.drawString(String.format(Locale.US, "%+.1f", lt), barX + barW + 9, ly + 4);
        }

        g2.dispose();
        ImageIO.write(img, "PNG", new File(outPath));
        System.out.println("Saved chart: " + outPath);
    }

    static Color correlationColor(double r) {
        double clamped = Math.max(-1.0, Math.min(1.0, r));
        if (clamped >= 0) {
            // White (255,255,255) -> Crimson (192, 57, 43)
            int red   = (int) Math.round(255 - clamped * (255 - 192));
            int green = (int) Math.round(255 - clamped * (255 - 57));
            int blue  = (int) Math.round(255 - clamped * (255 - 43));
            return new Color(red, green, blue);
        } else {
            double t = -clamped;
            // White (255,255,255) -> Steel Blue (41, 128, 185)
            int red   = (int) Math.round(255 - t * (255 - 41));
            int green = (int) Math.round(255 - t * (255 - 128));
            int blue  = (int) Math.round(255 - t * (255 - 185));
            return new Color(red, green, blue);
        }
    }

    /** Chart 5: 3x4 Grid of Heart Disease Rate (% Yes) Across Categorical Attributes */
    static void plotCategoricalTargetRate(List<String[]> rows, Map<String, Integer> colIndex,
                                          boolean[] isYesArr, int yesCount, String outPath) throws IOException {
        int cols = 4, rowsGrid = 3;
        int width = 1640, height = 1120;
        BufferedImage img = new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);
        Graphics2D g2 = createCanvas(img);

        int n = rows.size();
        double baselinePct = 100.0 * yesCount / n;

        g2.setColor(COLOR_TEXT);
        g2.setFont(new Font("SansSerif", Font.BOLD, 22));
        drawCenteredString(g2, "Heart Disease Rate (% Yes) by Categorical Attribute", width / 2, 38);

        g2.setColor(COLOR_SUBTEXT);
        g2.setFont(new Font("SansSerif", Font.PLAIN, 13));
        drawCenteredString(g2, String.format(Locale.US,
                "Dashed line = Overall dataset positive rate (%.2f%%)   |   Labels show %% Yes (category count)",
                baselinePct), width / 2, 60);

        int marginX = 40, marginTop = 82, marginBottom = 35;
        int cellW = (width - 2 * marginX) / cols;
        int cellH = (height - marginTop - marginBottom) / rowsGrid;

        Stroke dashedBase = new BasicStroke(1.5f, BasicStroke.CAP_BUTT, BasicStroke.JOIN_BEVEL, 0, new float[]{5f, 4f}, 0);

        for (int idx = 0; idx < CATEGORICAL_COLS.length; idx++) {
            String colName = CATEGORICAL_COLS[idx];
            int cIdx = colIndex.get(colName);
            LinkedHashMap<String, int[]> table = new LinkedHashMap<>();
            for (int i = 0; i < n; i++) {
                String cat = rows.get(i)[cIdx];
                int[] counts = table.computeIfAbsent(cat, k -> new int[2]);
                if (isYesArr[i]) counts[1]++;
                else counts[0]++;
            }

            List<String> cats = new ArrayList<>(table.keySet());
            Collections.sort(cats);

            double maxPct = baselinePct;
            for (String cat : cats) {
                int[] counts = table.get(cat);
                int tot = counts[0] + counts[1];
                double pct = tot > 0 ? 100.0 * counts[1] / tot : 0.0;
                if (pct > maxPct) maxPct = pct;
            }
            double yMax = Math.min(100.0, Math.max(35.0, Math.ceil(maxPct * 1.35 / 10.0) * 10.0));

            int r = idx / cols, c = idx % cols;
            int x0 = marginX + c * cellW;
            int y0 = marginTop + r * cellH;
            int pLeft = x0 + 48, pRight = x0 + cellW - 18, pTop = y0 + 36, pBottom = y0 + cellH - 44;
            int pW = pRight - pLeft, pH = pBottom - pTop;

            g2.setColor(COLOR_PANEL_BG);
            g2.fillRect(pLeft, pTop, pW, pH);

            g2.setColor(COLOR_TEXT);
            g2.setFont(new Font("SansSerif", Font.BOLD, 13));
            drawCenteredString(g2, colName, (pLeft + pRight) / 2, pTop - 10);

            // Grid
            g2.setFont(new Font("SansSerif", Font.PLAIN, 10));
            for (int t = 0; t <= 4; t++) {
                double val = yMax * t / 4.0;
                int y = pBottom - (int) Math.round((double) pH * t / 4.0);
                g2.setColor(COLOR_GRID);
                g2.drawLine(pLeft, y, pRight, y);
                g2.setColor(COLOR_SUBTEXT);
                String lbl = String.format(Locale.US, "%.0f%%", val);
                FontMetrics fm = g2.getFontMetrics();
                g2.drawString(lbl, pLeft - fm.stringWidth(lbl) - 5, y + 4);
            }

            // Bars
            int kCount = cats.size();
            int barW = Math.min(52, Math.max(22, (pW - 20) / Math.max(1, kCount * 2)));
            for (int k = 0; k < kCount; k++) {
                String cat = cats.get(k);
                int[] counts = table.get(cat);
                int tot = counts[0] + counts[1];
                double pct = tot > 0 ? 100.0 * counts[1] / tot : 0.0;

                int centerX = pLeft + pW * (2 * k + 1) / (2 * kCount);
                int barH = (int) Math.round(pct / yMax * pH);
                int barX = centerX - barW / 2;
                int barY = pBottom - barH;

                g2.setColor(pct >= baselinePct ? COLOR_YES : COLOR_NO);
                g2.fillRect(barX, barY, barW, barH);

                g2.setColor(COLOR_TEXT);
                g2.setFont(new Font("SansSerif", Font.BOLD, 10));
                drawCenteredString(g2, String.format(Locale.US, "%.1f%%", pct), centerX, barY - 14);
                g2.setColor(COLOR_SUBTEXT);
                g2.setFont(new Font("SansSerif", Font.PLAIN, 9));
                drawCenteredString(g2, "(n=" + tot + ")", centerX, barY - 3);

                g2.setColor(COLOR_TEXT);
                g2.setFont(new Font("SansSerif", Font.BOLD, 11));
                drawCenteredString(g2, cat, centerX, pBottom + 16);
            }

            // Baseline reference line
            Stroke oldStroke = g2.getStroke();
            int baseY = pBottom - (int) Math.round(baselinePct / yMax * pH);
            g2.setColor(new Color(40, 40, 40));
            g2.setStroke(dashedBase);
            g2.drawLine(pLeft, baseY, pRight, baseY);
            g2.setStroke(oldStroke);

            // Axes
            g2.setColor(COLOR_AXIS);
            g2.drawLine(pLeft, pTop, pLeft, pBottom);
            g2.drawLine(pLeft, pBottom, pRight, pBottom);
        }

        g2.dispose();
        ImageIO.write(img, "PNG", new File(outPath));
        System.out.println("Saved chart: " + outPath);
    }

    // =================================================================
    // Statistical Helpers
    // =================================================================
    static double[] descriptiveStats(double[] values) {
        double[] sorted = values.clone();
        Arrays.sort(sorted);
        double mean = Utils.mean(values);
        double std = values.length > 1 ? Math.sqrt(Utils.variance(values)) : 0.0;
        double min = sorted[0];
        double max = sorted[sorted.length - 1];
        double q1 = percentile(sorted, 0.25);
        double median = percentile(sorted, 0.50);
        double q3 = percentile(sorted, 0.75);
        return new double[]{values.length, mean, std, min, q1, median, q3, max};
    }

    static int countOutliersIQR(double[] values) {
        double[] sorted = values.clone();
        Arrays.sort(sorted);
        double q1 = percentile(sorted, 0.25);
        double q3 = percentile(sorted, 0.75);
        double iqr = q3 - q1;
        double lower = q1 - 1.5 * iqr;
        double upper = q3 + 1.5 * iqr;
        int count = 0;
        for (double v : values) {
            if (v < lower || v > upper) count++;
        }
        return count;
    }

    static double percentile(double[] sortedValues, double p) {
        double idx = p * (sortedValues.length - 1);
        int lo = (int) Math.floor(idx);
        int hi = (int) Math.ceil(idx);
        if (lo == hi) return sortedValues[lo];
        double frac = idx - lo;
        return sortedValues[lo] + frac * (sortedValues[hi] - sortedValues[lo]);
    }

    // =================================================================
    // Build a Weka Instances object
    // =================================================================
    static Instances buildInstances(List<String[]> rows, Map<String, Integer> colIndex) {
        Map<String, List<String>> nominalDomains = new LinkedHashMap<>();
        for (String col : CATEGORICAL_COLS) {
            nominalDomains.put(col, sortedDistinctValues(rows, colIndex.get(col)));
        }
        nominalDomains.put(TARGET_COL, sortedDistinctValues(rows, colIndex.get(TARGET_COL)));

        ArrayList<Attribute> attributes = new ArrayList<>();
        for (String col : NUMERIC_COLS) {
            attributes.add(new Attribute(safeName(col)));
        }
        for (String col : CATEGORICAL_COLS) {
            attributes.add(new Attribute(safeName(col), nominalDomains.get(col)));
        }
        attributes.add(new Attribute(safeName(TARGET_COL), nominalDomains.get(TARGET_COL)));

        Instances data = new Instances("heart_disease", attributes, rows.size());
        data.setClassIndex(attributes.size() - 1);

        for (String[] row : rows) {
            double[] values = new double[attributes.size()];
            int attrIdx = 0;
            for (String col : NUMERIC_COLS) {
                values[attrIdx] = Double.parseDouble(row[colIndex.get(col)]);
                attrIdx++;
            }
            for (String col : CATEGORICAL_COLS) {
                values[attrIdx] = attributes.get(attrIdx).indexOfValue(row[colIndex.get(col)]);
                attrIdx++;
            }
            values[attrIdx] = attributes.get(attrIdx).indexOfValue(row[colIndex.get(TARGET_COL)]);
            data.add(new DenseInstance(1.0, values));
        }
        return data;
    }

    static String safeName(String col) {
        return col.replace(' ', '_');
    }

    static List<String> sortedDistinctValues(List<String[]> rows, int idx) {
        TreeSet<String> set = new TreeSet<>();
        for (String[] row : rows) {
            set.add(row[idx]);
        }
        return new ArrayList<>(set);
    }

    // =================================================================
    // Stratified 80/20 split using Weka's own stratify/trainCV/testCV
    // =================================================================
    static Instances[] stratifiedSplit80_20(Instances data, int seed) {
        Instances shuffled = new Instances(data);
        shuffled.randomize(new Random(seed));
        shuffled.stratify(5);
        Instances train = shuffled.trainCV(5, 0);
        Instances test = shuffled.testCV(5, 0);
        return new Instances[]{train, test};
    }

    static void printClassRatio(String label, Instances data) {
        int[] counts = new int[data.classAttribute().numValues()];
        for (int i = 0; i < data.numInstances(); i++) {
            counts[(int) data.instance(i).classValue()]++;
        }
        StringBuilder sb = new StringBuilder(label + ": ");
        for (int i = 0; i < counts.length; i++) {
            sb.append(data.classAttribute().value(i)).append("=")
                    .append(String.format(Locale.US, "%.2f%%", 100.0 * counts[i] / data.numInstances()))
                    .append("  ");
        }
        System.out.println(sb);
    }

    // =================================================================
    // ARFF export
    // =================================================================
    static void saveArff(Instances data, String relationName, String outPath) throws IOException {
        data.setRelationName(relationName);
        ArffSaver saver = new ArffSaver();
        saver.setInstances(data);
        saver.setFile(new File(outPath));
        saver.writeBatch();
        System.out.println("Saved: " + outPath + "  (" + data.numInstances() + " instances)");
    }
}
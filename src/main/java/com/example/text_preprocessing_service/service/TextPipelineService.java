package com.example.text_preprocessing_service.service;

import opennlp.tools.doccat.*;
import opennlp.tools.stemmer.PorterStemmer;
import opennlp.tools.tokenize.SimpleTokenizer;
import opennlp.tools.tokenize.WhitespaceTokenizer;
import opennlp.tools.util.*;
import org.springframework.stereotype.Service;

import java.io.*;
import java.nio.charset.StandardCharsets;
import java.util.*;
import java.util.stream.Collectors;

@Service
public class TextPipelineService {


    public Map<String, Object> executePipeline(String rawText) {
        Map<String, Object> steps = new LinkedHashMap<>();
        steps.put("1_raw_text", rawText);


        String normalized = rawText.toLowerCase().replaceAll("[^a-zA-Z0-9\\s]", "");
        steps.put("2_normalized", normalized);

        // Токенізація
        String[] tokens = SimpleTokenizer.INSTANCE.tokenize(normalized);
        steps.put("3_tokenized", tokens);

        // Стемінг
        PorterStemmer stemmer = new PorterStemmer();
        List<String> stemmed = Arrays.stream(tokens)
                .map(stemmer::stem) // Виправлено: прибрано надлишковий каст (String)
                .collect(Collectors.toList());
        steps.put("4_stemmed", stemmed);

        return steps;
    }

    // 2. Порівняння різних методів токенізації
    public Map<String, Object> compareTokenizers(String text) {
        Map<String, Object> comparison = new HashMap<>();
        comparison.put("whitespace_tokenizer", WhitespaceTokenizer.INSTANCE.tokenize(text));
        comparison.put("simple_tokenizer", SimpleTokenizer.INSTANCE.tokenize(text));
        return comparison;
    }

    // 3. Навчання DocumentCategorizer та оцінка точності (Accuracy)
    public Map<String, Object> trainAndEvaluate() {
        try {
            String trainData = """
                               SUPPORT password reset login credentials issue account
                               SUPPORT cannot access my profile page locked out
                               BILLING invoice payment credit card charge refund billing
                               BILLING subscription price cost money order checkout
                               """;

            String testData = """
                              SUPPORT login failure account credentials
                              BILLING invoice refund charge payment
                              """;

            // Навчання моделі
            ObjectStream<DocumentSample> trainStream = createSampleStream(trainData);
            TrainingParameters params = new TrainingParameters();
            params.put(TrainingParameters.ITERATIONS_PARAM, "50");
            params.put(TrainingParameters.CUTOFF_PARAM, "1");

            DoccatModel trainedModel = DocumentCategorizerME.train("en", trainStream, params, new DoccatFactory());

            // Оцінка точності за допомогою DocumentCategorizerEvaluator
            DocumentCategorizerME categorizer = new DocumentCategorizerME(trainedModel);
            DocumentCategorizerEvaluator evaluator = new DocumentCategorizerEvaluator(categorizer);

            ObjectStream<DocumentSample> testStream = createSampleStream(testData);
            evaluator.evaluate(testStream);

            long testSamplesCount = testData.strip().lines().count();

            Map<String, Object> metrics = new HashMap<>();
            metrics.put("status", "Model trained successfully");
            metrics.put("evaluated_samples_count", testSamplesCount);
            metrics.put("accuracy_score", evaluator.getAccuracy());

            return metrics;
        } catch (IOException e) {
            throw new RuntimeException("Помилка оцінки точності класифікації", e);
        }
    }

    private ObjectStream<DocumentSample> createSampleStream(String data) throws IOException {
        InputStream dataStream = new ByteArrayInputStream(data.getBytes(StandardCharsets.UTF_8));
        ObjectStream<String> lineStream = new PlainTextByLineStream(() -> dataStream, StandardCharsets.UTF_8);
        return new DocumentSampleStream(lineStream);
    }
}
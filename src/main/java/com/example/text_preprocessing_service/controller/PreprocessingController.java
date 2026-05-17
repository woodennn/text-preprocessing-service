package com.example.text_preprocessing_service.controller;

import com.example.text_preprocessing_service.service.TextPipelineService;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;

import java.util.Map;

@RestController
@RequestMapping("/api/v1/preprocessing")
public class PreprocessingController {

    private final TextPipelineService pipelineService;

    public PreprocessingController(TextPipelineService pipelineService) {
        this.pipelineService = pipelineService;
    }

    @PostMapping("/pipeline")
    public ResponseEntity<Map<String, Object>> runPipeline(@RequestBody Map<String, String> request) {
        String text = request.get("text");
        return ResponseEntity.ok(pipelineService.executePipeline(text));
    }

    @PostMapping("/compare")
    public ResponseEntity<Map<String, Object>> compare(@RequestBody Map<String, String> request) {
        String text = request.get("text");
        return ResponseEntity.ok(pipelineService.compareTokenizers(text));
    }

    @PostMapping("/evaluate")
    public ResponseEntity<Map<String, Object>> evaluateModel() {
        return ResponseEntity.ok(pipelineService.trainAndEvaluate());
    }
}
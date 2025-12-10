package com.example.ai_project.controller;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.client.RestTemplate;

import java.util.HashMap;
import java.util.Map;
@RestController
@RequestMapping("/ai")
public class AiController {
    private final RestTemplate restTemplate = new RestTemplate();
    @Value("${PY_AI_URL:http://localhost:8000/api/calc}")
    private String pythonUrl;

    // This is the Python LangGraph service URL (container or local)
    private static final String DEFAULT_URL  = "http://localhost:8000/api/calc";

    @PostMapping("/calc")
    public Map<String, Object> calc(@RequestBody Map<String, String> body) {
        String expression = body.get("query");
        String url = pythonUrl != null ? pythonUrl : DEFAULT_URL;
        Map<String, String> req = new HashMap<>();
        req.put("query", expression);

        ResponseEntity<Map> response =
                restTemplate.postForEntity(url, req, Map.class);

        Map<String, Object> result = new HashMap<>();
        result.put("answer", response.getBody().get("answer"));
        result.put("llm_calls", response.getBody().get("llm_calls"));
        return result;
    }
}

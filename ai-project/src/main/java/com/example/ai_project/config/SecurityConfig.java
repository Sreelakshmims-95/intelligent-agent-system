package com.example.ai_project.config;

import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.http.HttpMethod;
import org.springframework.security.config.Customizer;
import org.springframework.security.config.annotation.web.builders.HttpSecurity;
import org.springframework.security.web.SecurityFilterChain;

@Configuration
public class SecurityConfig {
    @Bean
    public SecurityFilterChain securityFilterChain(HttpSecurity http) throws Exception {

        http
                // For API + simple UI, disabling CSRF is okay (no login forms)
                .csrf(csrf -> csrf.disable())
                .authorizeHttpRequests(auth -> auth
                        // allow your index.html and static assets
                        .requestMatchers("/", "/index.html", "/static/**", "/css/**", "/js/**").permitAll()
                        // allow your AI endpoint without auth
                        .requestMatchers(HttpMethod.POST, "/ai/calc").permitAll()
                        // everything else can still require auth if you want
                        .anyRequest().authenticated()
                )
                // basic login for other endpoints (optional)
                .httpBasic(Customizer.withDefaults());

        return http.build();
    }
}

import openai
import time
import logging

class GPT4:

    def __init__(self, max_tokens=1024, temperature=0.0, logprobs=None, n=1, engine='gpt-4o-2024-08-06',
        frequency_penalty=0, presence_penalty=0, stop=None, rstrip=False, 
        api_key=None, api_provider='openai', base_url=None, **kwargs):

        self.max_tokens = max_tokens
        self.temperature = temperature
        self.rstrip = rstrip
        self.engine = engine
        self.api_provider = api_provider
        self.api_key = api_key or 'your_openai_api_here'
        
        # Initialize client based on provider
        if api_provider == 'openai' or api_provider == 'deepseek':
            self.client = openai.OpenAI(api_key=self.api_key, base_url=base_url)
        elif api_provider == 'gemini':
            try:
                import google.generativeai as genai
                genai.configure(api_key=self.api_key)
                # Remove 'models/' prefix if present, as GenerativeModel doesn't need it
                model_name = self.engine.replace('models/', '') if self.engine.startswith('models/') else self.engine
                self.client = genai.GenerativeModel(model_name)
            except ImportError:
                raise ImportError("Please install google-generativeai: pip install google-generativeai")
        elif api_provider == 'anthropic':
            try:
                from anthropic import Anthropic
                self.client = Anthropic(api_key=self.api_key)
            except ImportError:
                raise ImportError("Please install anthropic: pip install anthropic")
        else:
            self.client = openai.OpenAI(api_key=self.api_key, base_url=base_url)

    def complete(self, prompt):
        if self.rstrip:
            prompt = prompt.rstrip()
        retry_interval_exp = 1

        while True:
            try:
                if self.api_provider == 'openai' or self.api_provider == 'deepseek':
                    response = self.client.chat.completions.create(
                        model=self.engine,
                        response_format={"type": "json_object"},
                        messages=[
                            {"role": "system", "content": "You are an expert in control engineering design."},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=self.temperature,
                        max_tokens=self.max_tokens
                    )
                    return response.choices[0].message.content
                elif self.api_provider == 'gemini':
                    response = self.client.generate_content(
                        prompt,
                        generation_config={
                            "temperature": self.temperature,
                            "max_output_tokens": self.max_tokens,
                        }
                    )
                    return response.text
                elif self.api_provider == 'anthropic':
                    response = self.client.messages.create(
                        model=self.engine,
                        max_tokens=self.max_tokens,
                        temperature=self.temperature,
                        system="You are an expert in control engineering design. Always respond with valid JSON.",
                        messages=[{"role": "user", "content": prompt}]
                    )
                    return response.content[0].text
                else:
                    raise ValueError(f"Unsupported API provider: {self.api_provider}")
            except (openai.RateLimitError, Exception) as e:
                if isinstance(e, openai.RateLimitError) or (hasattr(e, 'status_code') and e.status_code == 429):
                    api_name = self.api_provider.upper() if hasattr(self, 'api_provider') else 'API'
                    logging.warning(f"Rate limit error ({api_name}). Retrying...")
                    time.sleep(max(4, 0.5 * (2 ** retry_interval_exp)))
                    retry_interval_exp += 1
                elif isinstance(e, openai.APIConnectionError) or (hasattr(e, 'status_code') and e.status_code >= 500):
                    logging.warning("API connection error. Retrying...")
                    time.sleep(max(4, 0.5 * (2 ** retry_interval_exp)))
                    retry_interval_exp += 1
                elif hasattr(e, 'status_code') and e.status_code in (400, 401, 403, 404):
                    logging.error(f"Non-retryable API error (status {e.status_code}): {e}")
                    raise
                else:
                    raise


class MultiAPIManager:
    """Manager for multiple API providers."""
    
    def __init__(self, api_configs):
        self.apis = {}
        for config in api_configs:
            name = config['name']
            api_provider = config.get('api_provider', 'openai')
            engine = config.get('engine', 'gpt-4o-2024-08-06')
            api_key = config.get('api_key')
            temperature = config.get('temperature', 0.0)
            max_tokens = config.get('max_tokens', 1024)
            base_url = config.get('base_url')

            self.apis[name] = GPT4(
                engine=engine,
                api_key=api_key,
                api_provider=api_provider,
                temperature=temperature,
                max_tokens=max_tokens,
                base_url=base_url
            )
    
    def get_api(self, name):
        return self.apis.get(name)
    
    def complete_parallel(self, prompt, api_names=None):
        """Complete prompt using multiple APIs in parallel."""
        import concurrent.futures
        
        if api_names is None:
            api_names = list(self.apis.keys())
        
        results = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(api_names)) as executor:
            futures = {executor.submit(self.apis[name].complete, prompt): name for name in api_names}
            for future in concurrent.futures.as_completed(futures):
                name = futures[future]
                try:
                    results[name] = future.result()
                except Exception as e:
                    results[name] = None
                    logging.error(f"Error calling {name}: {e}")
        
        return results

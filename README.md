Códigos e explicações do minicurso de IA e Sistemas de Recomendação da SAINF 2025

## 1. Chatbot
- Linguagem: Python
- Onde: [Google Colab](https://colab.research.google.com/drive/)

```python
!pip install transformers torch --quiet
```
```python
from transformers import pipeline

pipe = pipeline('text-generation', model="Shekswess/trlm-135m")
```
```python
prompt = "Who are you?"
saida = pipe(prompt, max_new_tokens=50)
print(saida[0]["generated_text"])
```

- criar chave de API no [Google AI Studio](https://aistudio.google.com/app/api-keys)

```python
!pip install -q -U google-genai
```
```python
from google import genai
API_KEY = "xxxxxxxxxxxxxxxxxxxxxx"
client = genai.Client(api_key = API_KEY)
response = client.models.generate_content(model="gemini-2.5-flash", contents="boa tarde tudo bem?")
print(response.text)
```

- contexto: https://github.com/RenanBpoy/minicursoSAINF/blob/main/Aula%201.py 

```python
contexto_loja = """
Nome da Loja: EsporteMax

Descrição geral:
A EsporteMax é uma loja especializada em artigos esportivos localizada em São Paulo, voltada para atletas profissionais, amadores e entusiastas do esporte. Nosso objetivo é oferecer produtos de alta qualidade, atendimento personalizado e tecnologia de ponta para potencializar o desempenho dos clientes em qualquer modalidade.

Produtos e categorias:
- Roupas esportivas (camisetas, shorts, calças, agasalhos)
- Calçados para corrida, futebol, basquete, vôlei e treino
- Equipamentos (halteres, colchonetes, bolas, mochilas, garrafas)
- Acessórios (faixas, munhequeiras, bonés, meias técnicas)
- Linha de nutrição esportiva (barras proteicas, isotônicos, suplementos)

Serviços adicionais:
- Entrega expressa para todo o Brasil
- Programa de fidelidade “MaxPoints”
- Consultoria gratuita com especialista esportivo (por agendamento)
- Troca garantida em até 30 dias
- Descontos exclusivos para academias e clubes parceiros

Diferenciais:
- Parceria com marcas como Nike, Adidas, Puma e Under Armour
- Linha sustentável “EcoFit”, feita com tecidos recicláveis
- Atendimento omnichannel (site, aplicativo e loja física)
- Inteligência artificial que recomenda produtos de acordo com o perfil do cliente

Contato:
- Site: www.esportemax.com.br
- WhatsApp: (11) 99999-1234
- E-mail: atendimento@esportemax.com.br
- Endereço: Av. Paulista, 1500 – São Paulo/SP

Missão:
Incentivar a prática esportiva e o bem-estar, oferecendo produtos e experiências que motivem as pessoas a superarem seus limites.
"""
```
```python
chat = client.chats.create(
    model="gemini-2.5-flash",
    history=[
        {
            "role":"user",
            "parts": [
                {"text": f"Você é um atentende virtual da loja EsporteMax. Use as informações abaixo para responder dúvidas dos clientes:\n{contexto_loja}"}
            ]
        }
    ]
)
```
```python
def perguntar(pergunta):
  resposta = chat.send_message(pergunta)
  print("Resposta: ", resposta.text)
pergunta = input("")
perguntar(pergunta)
```

## 2. Sistemas de recomendação – filmes
- transformar textos em valores numéricos e comparar similaridades
- `tfidf` – compara palavras chaves (Cossenos)
```python
import requests
from IPython.display import display, HTML

API_KEY = "xxxxxxxxxxxxxxxxxxxxxxxx"
BASE_URL = "https://api.themoviedb.org/3"
IMAGE_BASE_URL = "https://image.tmdb.org/t/p/w500"

def get_movies(endpoint, pages=5, params={}):
    all_results = []
    for page in range(1, pages + 1):
        url = f"{BASE_URL}/{endpoint}"
        params["api_key"] = API_KEY
        params["language"] = "pt-BR"
        params["page"] = page
        r = requests.get(url, params=params)
        if r.status_code == 200:
            results = r.json().get("results", [])
            all_results.extend(results)
        else:
            break
    return all_results

def get_movie_details(movie_id):
    url = f"{BASE_URL}/movie/{movie_id}"
    params = {"api_key": API_KEY, "language": "pt-BR"}
    r = requests.get(url, params=params)
    return r.json()

def render_netflix_ui(sections):
    style = """
    <style>
      body { background:#141414; color:white; font-family:Arial; }
      .navbar { padding:20px; font-size:28px; font-weight:bold; color:#e50914; background:#000; }
      .section { margin:20px; }
      .section h3 { margin:10px 0; font-size:20px; }
      .row { display:flex; overflow-x:auto; scrollbar-width:none; }
      .row::-webkit-scrollbar { display:none; }
      .card {
        min-width:150px; height:220px; margin-right:10px; border-radius:6px;
        background-size:cover; background-position:center; flex-shrink:0;
        transition:transform 0.3s; cursor:pointer; position:relative;
      }
      .card:hover { transform:scale(1.08); }
      .card span {
        position:absolute; bottom:5px; left:5px; font-size:12px;
        background:rgba(0,0,0,0.6); padding:2px 5px; border-radius:3px;
      }
    </style>
    """
    html = '<div class="navbar">Netflix</div>'
    for section, items in sections.items():
        html += f'<div class="section"><h3>{section}</h3><div class="row">'
        for item in items:
            html += f"""
            <div class="card" style="background-image:url('{item['img']}');">
              <span>{item['title']}</span>
            </div>
            """
        html += '</div></div>'
    display(HTML(style + html))
```
```python
populares = get_movies("movie/popular")[:10]
melhores = get_movies("movie/top_rated")[:10]
lancamentos = get_movies("movie/now_playing")[:10]

movie_id = 299534
filme_base = get_movie_details(movie_id)
filme_nome = filme_base.get("title", "desconhecido")

similares = get_movies(f"movie/{movie_id}/similar")[:10]
```
```python
!pip install scikit-learn --quiet
```
```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

base = get_movies("movie/popular")[:300]
textos = [f.get("overview") for f in base]

tfidf = TfidfVectorizer().fit_transform(textos)

indice_filme = 0
for i, f in enumerate(base):
  if f["title"] == filme_nome:
    indice_filme = i
    break

similaridades = cosine_similarity(tfidf[indice_filme], tfidf)[0]

indices = np.argsort(similaridades)[::-1][1:11]

similares = [
        {"title": base[i]["title"], "poster_path": base[i]["poster_path"]}
        for i in indices if base[i].get("poster_path")
    ]
```
```python
sections_data = {
    "Recomendados para voce": [
        {"title": m["title"], "img": IMAGE_BASE_URL + m["poster_path"]}
        for m in populares if m.get("poster_path")
    ],
    "Melhores avaliados": [
        {"title": m["title"], "img": IMAGE_BASE_URL + m["poster_path"]}
        for m in melhores if m.get("poster_path")
    ],
    "Lançamentos": [
        {"title": m["title"], "img": IMAGE_BASE_URL + m["poster_path"]}
        for m in lancamentos if m.get("poster_path")
    ],
    f"Porque voce assistiu {filme_nome}": [
        {"title": m["title"], "img": IMAGE_BASE_URL + m["poster_path"]}
        for m in similares if m.get("poster_path")
    ]
}
```
```python
render_netflix_ui(sections_data)
```



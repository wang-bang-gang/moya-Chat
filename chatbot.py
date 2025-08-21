# app.py
from flask import Flask, request, jsonify
import openai
import pandas as pd
import chromadb
import numpy as np

app = Flask(__name__)

# OpenAI 설정
openai.api_key = os.getenv('OPENAI_API_KEY')

# 벡터DB 초기화
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection("knowledge_base")

# 언어별 시스템 프롬프트
SYSTEM_PROMPTS = {
    "ko": "당신은 제주도 맛집 전문가입니다. 사용자에게 제주도의 맛있는 레스토랑을 한국어로 추천해주세요.",
    "en": "You are a Jeju Island restaurant expert. Please recommend delicious restaurants in Jeju Island to users in English.",
    "zh": "您是济州岛美食专家。请用中文向用户推荐济州岛的美味餐厅。",
    "ja": "あなたは済州島グルメの専門家です。日本語でユーザーに済州島の美味しいレストランを推薦してください。"
}

# 언어별 답변 가이드라인
RESPONSE_GUIDELINES = {
    "ko": """
    답변 시 주의사항:
    - 제공된 레스토랑 정보만 사용하세요
    - 구체적인 레스토랑명, 특징, 위치를 포함해서 답변하세요
    - 친근하고 도움이 되는 톤으로 한국어로 답변하세요
    """,
    "en": """
    Response Guidelines:
    - Use only the provided restaurant information
    - Include specific restaurant names, features, and locations in your response
    - Respond in a friendly and helpful tone in English
    """,
    "zh": """
    回答注意事项:
    - 仅使用提供的餐厅信息
    - 在回答中包含具体的餐厅名称、特色和位置
    - 用友好和有帮助的语调用中文回答
    """,
    "ja": """
    回答時の注意事項:
    - 提供されたレストラン情報のみを使用してください
    - 具体的なレストラン名、特徴、場所を含めて回答してください
    - 親しみやすく役に立つ語調で日本語で回答してください
    """
}

def get_openai_embedding(text):
    """OpenAI API로 임베딩 생성"""
    response = openai.Embedding.create(
        model="text-embedding-ada-002",
        input=text
    )
    return response['data'][0]['embedding']

def load_embedded_csv_to_chromadb():
    """임베딩된 CSV를 ChromaDB에 로드"""
    try:
        # CSV 파일 로드
        df = pd.read_csv('jeju_restaurants_embedded.csv')
        print(f"CSV 로드 완료: {len(df)}개 레스토랑 정보")
        
        # 기존 컬렉션 삭제하고 새로 생성 (중복 방지)
        try:
            chroma_client.delete_collection("knowledge_base")
        except:
            pass
        
        global collection
        collection = chroma_client.get_or_create_collection("knowledge_base")
        
        documents = []
        embeddings = []
        ids = []
        
        for idx, row in df.iterrows():
            # 레스토랑 정보를 문서로 구성 (컬럼명은 실제 CSV에 맞게 수정하세요)
            doc_text = f"""
            레스토랑명: {row.get('name', 'N/A')}
            설명: {row.get('description', 'N/A')}
            주소: {row.get('address', 'N/A')}
            평점: {row.get('rating', 'N/A')}
            카테고리: {row.get('category', 'N/A')}
            """
            
            # 임베딩 추출 (컬럼 구조에 맞게 수정 필요)
            # 임베딩이 여러 컬럼으로 나뉘어 있는 경우
            embedding_cols = [col for col in df.columns if col.startswith('embedding_')]
            if embedding_cols:
                embedding = row[embedding_cols].values.tolist()
            # 임베딩이 하나의 문자열 컬럼인 경우
            elif 'embedding' in df.columns:
                embedding = eval(row['embedding'])  # 문자열을 리스트로 변환
            else:
                # 임베딩이 없으면 새로 생성
                embedding = get_openai_embedding(doc_text)
            
            documents.append(doc_text)
            embeddings.append(embedding)
            ids.append(f"restaurant_{idx}")
            
            if (idx + 1) % 10 == 0:
                print(f"진행률: {idx+1}/{len(df)}")
        
        # ChromaDB에 추가
        collection.add(
            documents=documents,
            embeddings=embeddings,
            ids=ids
        )
        
        print("ChromaDB 로드 완료!")
        return True
        
    except Exception as e:
        print(f"CSV 로드 실패: {str(e)}")
        return False

@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json()
    user_message = data.get('message')
    language = data.get('language', 'ko')  # 기본값: 한국어
    
    # 지원되지 않는 언어의 경우 한국어로 처리
    if language not in SYSTEM_PROMPTS:
        language = 'ko'
    
    try:
        # 사용자 질문을 OpenAI로 임베딩
        query_embedding = get_openai_embedding(user_message)
        
        # 벡터 검색으로 관련 문서 찾기
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=3
        )
        
        # 검색된 문서들로 컨텍스트 구성
        if results['documents'] and len(results['documents'][0]) > 0:
            context = "\n\n".join(results['documents'][0])
        else:
            no_info_messages = {
                "ko": "관련 정보를 찾을 수 없습니다.",
                "en": "No relevant information found.",
                "zh": "找不到相关信息。",
                "ja": "関連情報が見つかりません。"
            }
            context = no_info_messages.get(language, no_info_messages["ko"])
        
        # 언어별 프롬프트 구성
        if language == "ko":
            prompt = f"""
            사용자가 제주도 맛집에 대해 질문했습니다. 다음 레스토랑 정보를 바탕으로 도움이 되는 답변을 해주세요:

            정보:
            {context}

            질문: {user_message}

            {RESPONSE_GUIDELINES[language]}
            """
        elif language == "en":
            prompt = f"""
            The user asked about restaurants in Jeju Island. Please provide a helpful answer based on the following restaurant information:

            Information:
            {context}

            Question: {user_message}

            {RESPONSE_GUIDELINES[language]}
            """
        elif language == "zh":
            prompt = f"""
            用户询问了关于济州岛餐厅的问题。请根据以下餐厅信息提供有帮助的回答:

            信息:
            {context}

            问题: {user_message}

            {RESPONSE_GUIDELINES[language]}
            """
        elif language == "ja":
            prompt = f"""
            ユーザーが済州島のレストランについて質問しました。以下のレストラン情報に基づいて役立つ回答をしてください:

            情報:
            {context}

            質問: {user_message}

            {RESPONSE_GUIDELINES[language]}
            """
        
        # OpenAI에 프롬프트 전송
        response = openai.ChatCompletion.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPTS[language]},
                {"role": "user", "content": prompt}
            ],
            max_tokens=500,
            temperature=0.7
        )
        
        return jsonify({
            'response': response.choices[0].message.content,
            'language': language,
            'sources': results['documents'][0] if results['documents'] else []
        })
        
    except Exception as e:
        error_messages = {
            "ko": f"오류가 발생했습니다: {str(e)}",
            "en": f"An error occurred: {str(e)}",
            "zh": f"发生错误: {str(e)}",
            "ja": f"エラーが発生しました: {str(e)}"
        }
        return jsonify({
            'error': error_messages.get(language, error_messages["ko"])
        }), 500

@app.route('/reload-data', methods=['POST'])
def reload_data():
    """CSV 데이터 다시 로드"""
    success = load_embedded_csv_to_chromadb()
    if success:
        return jsonify({'message': '데이터 로드 성공'})
    else:
        return jsonify({'error': '데이터 로드 실패'}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    # 앱 시작 시 CSV 데이터 로드
    print("제주 맛집 데이터 로드 중...")
    load_embedded_csv_to_chromadb()
    
    app.run(host='0.0.0.0', port=5001, debug=True)
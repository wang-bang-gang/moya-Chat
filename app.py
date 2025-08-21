# app.py - 간단한 제주 맛집 챗봇 (영구 저장 버전)
from flask import Flask, request, jsonify
import openai
import pandas as pd
import chromadb
import os
from dotenv import load_dotenv

# .env 파일 로드
load_dotenv()

app = Flask(__name__)

# OpenAI 설정 (환경변수에서 가져오기)
openai.api_key = os.getenv('OPENAI_API_KEY')

# ChromaDB 초기화 (영구 저장소 사용)
chroma_persist_directory = "./chroma_db"
chroma_client = chromadb.PersistentClient(path=chroma_persist_directory)

# 언어별 시스템 프롬프트
SYSTEM_PROMPTS = {
    "ko": "당신은 제주도 맛집 전문가입니다. 사용자에게 제주도의 맛있는 레스토랑을 한국어로 추천해주세요.",
    "en": "You are a Jeju Island restaurant expert. Please recommend delicious restaurants in Jeju Island to users in English.",
    "zh": "您是济州岛美食专家。请用中文向用户推荐济州岛的美味餐厅。",
    "ja": "あなたは済州島グルメの専門家です。日本語でユーザーに済州島の美味しいレストランを推薦してください。"
}

def check_and_load_data():
    """기존 데이터가 있는지 확인하고, 없으면 로드"""
    try:
        # 기존 컬렉션 가져오기 시도
        collection = chroma_client.get_collection("jeju_restaurants")
        
        # 컬렉션에 데이터가 있는지 확인
        count = collection.count()
        print(f"기존 데이터 발견: {count}개 레스토랑 정보")
        
        if count > 0:
            print("기존 ChromaDB 데이터를 사용합니다.")
            return collection
        else:
            print("빈 컬렉션입니다. 데이터를 로드합니다.")
            return load_data_to_chromadb(collection)
            
    except Exception as e:
        print(f"기존 컬렉션이 없습니다: {str(e)}")
        print("새로운 컬렉션을 생성하고 데이터를 로드합니다.")
        collection = chroma_client.create_collection("jeju_restaurants")
        return load_data_to_chromadb(collection)

def load_data_to_chromadb(collection):
    """데이터를 ChromaDB에 로드"""
    try:
        # 먼저 CSV 파일 시도
        df = pd.read_csv('jeju_restaurants_for_embedding.csv')
        print(f"CSV 파일 로드: {len(df)}개 레스토랑")
        return load_csv_data(collection, df)
    except:
        print("CSV 파일이 없습니다. 더미 데이터를 사용합니다.")
        return load_dummy_data(collection)

def load_csv_data(collection, df):
    """CSV 데이터를 ChromaDB에 로드"""
    documents = []
    metadatas = []
    ids = []
    
    for idx, row in df.iterrows():
        doc_text = f"""
레스토랑명: {row.get('name', 'N/A')}
설명: {row.get('description', 'N/A')}
주소: {row.get('address', 'N/A')}
카테고리: {row.get('category', 'N/A')}
평점: {row.get('rating', 'N/A')}
전화번호: {row.get('phone', 'N/A')}
영업시간: {row.get('hours', 'N/A')}
특징: {row.get('features', 'N/A')}
""".strip()
        
        metadata = {
            'name': str(row.get('name', '')),
            'category': str(row.get('category', '')),
            'address': str(row.get('address', ''))
        }
        
        documents.append(doc_text)
        metadatas.append(metadata)
        ids.append(f"restaurant_{idx}")
    
    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )
    
    print("CSV 데이터 로드 완료!")
    return collection

def load_dummy_data(collection):
    """더미 데이터를 ChromaDB에 로드"""
    dummy_restaurants = [
        {
            "name": "돔베돈가스",
            "description": "제주도에서 가장 유명한 돈가스 전문점. 두툼한 돈가스와 특제 소스가 일품",
            "address": "제주시 중앙로 123",
            "category": "한식",
            "rating": "4.5",
            "phone": "064-123-4567",
            "hours": "11:00-21:00",
            "features": "주차가능, 포장가능, 맛있는 돈가스"
        },
        {
            "name": "흑돼지거리",
            "description": "제주 흑돼지 전문점. 신선한 흑돼지 고기로 만든 구이가 유명",
            "address": "제주시 흑돼지거리 456",
            "category": "고기구이",
            "rating": "4.8",
            "phone": "064-234-5678",
            "hours": "17:00-24:00",
            "features": "흑돼지 전문, 단체석 가능, 주차가능"
        },
        {
            "name": "해녀의집",
            "description": "제주 바다에서 직접 잡은 싱싱한 해산물 전문 맛집",
            "address": "제주시 바닷가 789",
            "category": "해산물",
            "rating": "4.2",
            "phone": "064-345-6789",
            "hours": "10:00-22:00",
            "features": "해산물 전문, 바다뷰, 싱싱한 회"
        },
        {
            "name": "제주 국수마을",
            "description": "제주 전통 고기국수와 멸치국수 전문점",
            "address": "제주시 국수길 101",
            "category": "국수",
            "rating": "4.3",
            "phone": "064-456-7890",
            "hours": "08:00-20:00",
            "features": "전통 국수, 저렴한 가격, 현지인 맛집"
        },
        {
            "name": "오션뷰 카페",
            "description": "제주 바다가 한눈에 보이는 멋진 뷰 카페",
            "address": "서귀포시 해안가 202",
            "category": "카페",
            "rating": "4.6",
            "phone": "064-567-8901",
            "hours": "09:00-22:00",
            "features": "오션뷰, 디저트 맛집, 인스타그램 핫플"
        }
    ]
    
    documents = []
    metadatas = []
    ids = []
    
    for idx, restaurant in enumerate(dummy_restaurants):
        doc_text = f"""
레스토랑명: {restaurant['name']}
설명: {restaurant['description']}
주소: {restaurant['address']}
카테고리: {restaurant['category']}
평점: {restaurant['rating']}
전화번호: {restaurant['phone']}
영업시간: {restaurant['hours']}
특징: {restaurant['features']}
""".strip()
        
        metadata = {
            'name': restaurant['name'],
            'category': restaurant['category'],
            'address': restaurant['address']
        }
        
        documents.append(doc_text)
        metadatas.append(metadata)
        ids.append(f"restaurant_{idx}")
    
    collection.add(
        documents=documents,
        metadatas=metadatas,
        ids=ids
    )
    
    print("더미 데이터 로드 완료!")
    return collection

# 전역 변수로 컬렉션 저장
collection = None

@app.route('/chat', methods=['POST'])
def chat():
    data = request.get_json()
    user_message = data.get('message')
    language = data.get('language', 'ko')
    
    if language not in SYSTEM_PROMPTS:
        language = 'ko'
    
    try:
        # ChromaDB에서 관련 문서 검색
        results = collection.query(
            query_texts=[user_message],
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
        
        # GPT에게 답변 요청
        if language == "ko":
            prompt = f"""
사용자가 제주도 맛집에 대해 질문했습니다. 다음 레스토랑 정보를 바탕으로 도움이 되는 답변을 해주세요:

정보:
{context}

질문: {user_message}

답변 시 주의사항:
- 제공된 레스토랑 정보만 사용하세요
- 구체적인 레스토랑명, 특징, 위치를 포함해서 답변하세요
- 친근하고 도움이 되는 톤으로 한국어로 답변하세요
"""
        else:
            prompt = f"""
The user asked about restaurants in Jeju Island. Please provide a helpful answer based on the following restaurant information:

Information:
{context}

Question: {user_message}

Please respond in {language} language.
"""
        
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

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy'})

@app.route('/data/status', methods=['GET'])
def data_status():
    """데이터 상태 확인 엔드포인트"""
    try:
        count = collection.count()
        return jsonify({
            'status': 'loaded',
            'count': count,
            'message': f'{count}개 레스토랑 정보가 로드되어 있습니다.'
        })
    except Exception as e:
        return jsonify({
            'status': 'error',
            'message': str(e)
        }), 500

if __name__ == '__main__':
    print("제주 맛집 챗봇 시작...")
    
    # 데이터 체크 및 로드 (영구 저장!)
    collection = check_and_load_data()
    
    print("서버 준비 완료!")
    app.run(host='0.0.0.0', port=5001, debug=True)
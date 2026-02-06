"""
Sentiment Analysis Module
Implements VADER, TextBlob, and optional BERT for sentiment classification
"""
import pandas as pd
from typing import Dict, Tuple
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob


class SentimentAnalyzer:
    """Performs sentiment analysis using multiple models"""
    
    def __init__(self, use_vader: bool = True, 
                 use_textblob: bool = True, 
                 use_bert: bool = False):
        """Initialize sentiment analysis models"""
        self.use_vader = use_vader
        self.use_textblob = use_textblob
        self.use_bert = use_bert
        
        # Initialize VADER
        if self.use_vader:
            self.vader_analyzer = SentimentIntensityAnalyzer()
        
        # Initialize BERT (optional, requires transformers)
        if self.use_bert:
            try:
                from transformers import pipeline
                self.bert_analyzer = pipeline(
                    "sentiment-analysis",
                    model="distilbert-base-uncased-finetuned-sst-2-english"
                )
            except Exception as e:
                print(f"Warning: Could not load BERT model: {e}")
                self.use_bert = False
    
    def analyze_vader(self, text: str) -> Dict[str, float]:
        """Analyze sentiment using VADER"""
        if not text or pd.isna(text):
            return {'compound': 0.0, 'pos': 0.0, 'neu': 0.0, 'neg': 0.0}
        
        scores = self.vader_analyzer.polarity_scores(str(text))
        return scores
    
    def analyze_textblob(self, text: str) -> Dict[str, float]:
        """Analyze sentiment using TextBlob"""
        if not text or pd.isna(text):
            return {'polarity': 0.0, 'subjectivity': 0.0}
        
        blob = TextBlob(str(text))
        return {
            'polarity': blob.sentiment.polarity,
            'subjectivity': blob.sentiment.subjectivity
        }
    
    def analyze_bert(self, text: str) -> Dict[str, any]:
        """Analyze sentiment using BERT"""
        if not self.use_bert or not text or pd.isna(text):
            return {'label': 'NEUTRAL', 'score': 0.0}
        
        try:
            result = self.bert_analyzer(str(text)[:512])[0]  # BERT has 512 token limit
            return result
        except Exception as e:
            print(f"BERT analysis error: {e}")
            return {'label': 'NEUTRAL', 'score': 0.0}
    
    def classify_sentiment(self, compound_score: float) -> str:
        """
        Classify sentiment based on compound score
        VADER compound score: -1 (most negative) to +1 (most positive)
        """
        if compound_score >= 0.05:
            return 'positive'
        elif compound_score <= -0.05:
            return 'negative'
        else:
            return 'neutral'
    
    def classify_textblob_sentiment(self, polarity: float) -> str:
        """
        Classify sentiment based on TextBlob polarity
        Polarity: -1 (most negative) to +1 (most positive)
        """
        if polarity > 0.1:
            return 'positive'
        elif polarity < -0.1:
            return 'negative'
        else:
            return 'neutral'
    
    def analyze_text(self, text: str, original_text: str = None) -> Dict:
        """
        Analyze text using all enabled models and return comprehensive results
        """
        results = {
            'original_text': original_text or text,
            'processed_text': text
        }
        
        # VADER Analysis
        if self.use_vader:
            vader_scores = self.analyze_vader(text)
            results['vader_compound'] = vader_scores['compound']
            results['vader_pos'] = vader_scores['pos']
            results['vader_neu'] = vader_scores['neu']
            results['vader_neg'] = vader_scores['neg']
            results['vader_sentiment'] = self.classify_sentiment(vader_scores['compound'])
        
        # TextBlob Analysis
        if self.use_textblob:
            textblob_scores = self.analyze_textblob(text)
            results['textblob_polarity'] = textblob_scores['polarity']
            results['textblob_subjectivity'] = textblob_scores['subjectivity']
            results['textblob_sentiment'] = self.classify_textblob_sentiment(
                textblob_scores['polarity']
            )
        
        # BERT Analysis
        if self.use_bert:
            bert_result = self.analyze_bert(text)
            results['bert_label'] = bert_result['label']
            results['bert_score'] = bert_result['score']
        
        # Determine final sentiment (using VADER as primary, TextBlob as secondary)
        if self.use_vader:
            results['final_sentiment'] = results['vader_sentiment']
        elif self.use_textblob:
            results['final_sentiment'] = results['textblob_sentiment']
        else:
            results['final_sentiment'] = 'neutral'
        
        return results
    
    def analyze_dataframe(self, df: pd.DataFrame, 
                         text_column: str = 'cleaned_text',
                         original_column: str = 'feedback_text') -> pd.DataFrame:
        """
        Analyze all feedback in a DataFrame
        """
        results_list = []
        
        for idx, row in df.iterrows():
            text = row[text_column] if text_column in df.columns else row[original_column]
            original = row[original_column] if original_column in df.columns else text
            
            result = self.analyze_text(text, original)
            results_list.append(result)
        
        # Create results DataFrame
        results_df = pd.DataFrame(results_list)
        
        # Combine with original DataFrame
        combined_df = pd.concat([df.reset_index(drop=True), results_df], axis=1)
        
        return combined_df
    
    def get_sentiment_statistics(self, df: pd.DataFrame, 
                                sentiment_column: str = 'final_sentiment') -> Dict:
        """
        Get statistics about sentiment distribution
        """
        if sentiment_column not in df.columns:
            return {}
        
        sentiment_counts = df[sentiment_column].value_counts()
        total = len(df)
        
        stats = {
            'total_feedback': total,
            'positive_count': sentiment_counts.get('positive', 0),
            'negative_count': sentiment_counts.get('negative', 0),
            'neutral_count': sentiment_counts.get('neutral', 0),
            'positive_percentage': (sentiment_counts.get('positive', 0) / total * 100) if total > 0 else 0,
            'negative_percentage': (sentiment_counts.get('negative', 0) / total * 100) if total > 0 else 0,
            'neutral_percentage': (sentiment_counts.get('neutral', 0) / total * 100) if total > 0 else 0
        }
        
        if 'vader_compound' in df.columns:
            stats['avg_vader_compound'] = df['vader_compound'].mean()
        
        if 'textblob_polarity' in df.columns:
            stats['avg_textblob_polarity'] = df['textblob_polarity'].mean()
        
        return stats

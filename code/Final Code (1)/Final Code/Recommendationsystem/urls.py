from django.contrib import admin
from django.urls import path
from . import index
from django.conf import settings
from django.conf.urls.static import static

urlpatterns = [



    path('Dashboard',index.Dashboard),
    path('index', index.index),
    path('about', index.about),
    path('member', index.member),
    path('login', index.login),
    path('dologin',index.dologin),
    path('registration', index.registration),
    path('Reg',index.Reg),
    path('Logout',index.Logout),


    
    path('send_tweet', index.send_tweet, name='send_tweet'),
    path('tweet_results', index.tweet_results, name='tweet_results'),
] + static(settings.STATIC_URL, document_root=settings.STATIC_ROOT) + static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)

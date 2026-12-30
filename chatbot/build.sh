#!/bin/bash
# Build chatbot container

# Get version of chatbot
string=`grep "VERSION =" app/core/config.py`
if [ -z "$string" ]; then
    echo "VERSION not found in app/core/config.py"
    exit 1
fi
version=$(echo $string | awk '{print $NF}' | sed 's/v//' | sed 's/"//g')

# Create Container
docker build -t chatbot:$version .

# Done
echo "Built: chatbot:$version"

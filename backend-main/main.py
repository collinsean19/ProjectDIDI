from agent import send_initial_message, send_update

chatIds = []

def sendFirstMessage(id, query_text):
    return send_initial_message(id, query_text)

def sendFollowupMessage(id, response):
    return send_update(id, response)

def sendMessage(id, text):
    return sendFirstMessage(id, text)
    # if id not in chatIds:
    #     chatIds.append(id)
    #     return sendFirstMessage(id, text)
    # else:
    #     return sendFollowupMessage(id, text)


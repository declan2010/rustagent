use serde::{Deserialize, Serialize};
use serde_json::Value;

/// One image attached to a user message. `data_base64` is raw base64 without a
/// `data:` prefix, `mime` is a type such as `image/png` or `image/jpeg`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ImageInput {
    pub mime: String,
    pub data_base64: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct Message {
    pub role: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: Some(Value::String(text.into())),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: Some(Value::String(text.into())),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    /// A user message that may carry images. Text-only messages keep the plain
    /// string content shape; with images the content is an OpenAI-compatible
    /// array of text and `image_url` data-URL parts.
    pub fn user_with_images(text: impl Into<String>, images: &[ImageInput]) -> Self {
        let text = text.into();
        if images.is_empty() {
            return Self::user(text);
        }
        let mut parts: Vec<Value> = Vec::with_capacity(images.len() + 1);
        parts.push(serde_json::json!({ "type": "text", "text": text }));
        for image in images {
            parts.push(serde_json::json!({
                "type": "image_url",
                "image_url": {
                    "url": format!("data:{};base64,{}", image.mime, image.data_base64)
                }
            }));
        }
        Self {
            role: "user".into(),
            content: Some(Value::Array(parts)),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn assistant(content: Option<Value>, tool_calls: Option<Vec<ToolCall>>) -> Self {
        Self {
            role: "assistant".into(),
            content,
            tool_calls,
            tool_call_id: None,
        }
    }

    pub fn tool(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: "tool".into(),
            content: Some(Value::String(content.into())),
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
        }
    }

    /// Flattens string or array content into plain text.
    pub fn text(&self) -> String {
        match &self.content {
            Some(Value::String(text)) => text.clone(),
            Some(Value::Array(parts)) => parts
                .iter()
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: FunctionCall,
}

#[derive(Clone, Debug, Serialize, Deserialize, Default)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Usage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Completion {
    pub message: Message,
    pub usage: Option<Usage>,
    /// The stop reason the endpoint reported ("stop", "length", ...). A
    /// "length" stop is the designed `OPENAI_NUM_PREDICT` bound: the agent
    /// keeps the partial text and reports the cap instead of failing.
    pub finish_reason: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_user_message_keeps_string_content() {
        let message = Message::user("hello");
        assert_eq!(message.content, Some(Value::String("hello".to_string())));
        assert_eq!(message.text(), "hello");
    }

    #[test]
    fn user_images_become_openai_content_parts() {
        let image = ImageInput {
            mime: "image/png".to_string(),
            data_base64: "aGVsbG8=".to_string(),
        };
        let message = Message::user_with_images("describe this", &[image]);
        let parts = message.content.as_ref().unwrap().as_array().expect("array");
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[0]["text"], "describe this");
        assert_eq!(parts[1]["type"], "image_url");
        assert_eq!(
            parts[1]["image_url"]["url"],
            "data:image/png;base64,aGVsbG8="
        );
        assert_eq!(message.text(), "describe this");
    }

    #[test]
    fn empty_images_keep_the_plain_user_shape() {
        let message = Message::user_with_images("hello", &[]);
        assert_eq!(message.content, Some(Value::String("hello".to_string())));
    }
}

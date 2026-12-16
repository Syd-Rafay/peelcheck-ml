import Foundation

enum APIError: LocalizedError {
    case invalidURL
    case unreachable(String)
    case serverError(Int, String)
    case invalidResponse

    var errorDescription: String? {
        switch self {
        case .invalidURL:
            return "The server address is not a valid URL."
        case .unreachable(let msg):
            return "Could not reach the Mac server: \(msg)"
        case .serverError(_, let msg):
            return msg
        case .invalidResponse:
            return "The server returned an unexpected response."
        }
    }
}

struct ServerErrorDetail: Decodable {
    let detail: String
}

final class APIClient {
    private let session: URLSession

    init() {
        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 20
        config.timeoutIntervalForResource = 30
        self.session = URLSession(configuration: config)
    }

    private func normalizedBaseURL(_ raw: String) throws -> URL {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines).trimmingCharacters(in: CharacterSet(charactersIn: "/"))
        guard !trimmed.isEmpty, let url = URL(string: trimmed), url.scheme != nil, url.host != nil else {
            throw APIError.invalidURL
        }
        return url
    }

    func testConnection(baseURLString: String) async throws -> HealthAPIResponse {
        let base = try normalizedBaseURL(baseURLString)
        let url = base.appendingPathComponent("health")
        var request = URLRequest(url: url)
        request.httpMethod = "GET"

        do {
            let (data, response) = try await session.data(for: request)
            guard let http = response as? HTTPURLResponse else {
                throw APIError.invalidResponse
            }
            guard (200...299).contains(http.statusCode) else {
                let detail = (try? JSONDecoder().decode(ServerErrorDetail.self, from: data))?.detail ?? "HTTP \(http.statusCode)"
                throw APIError.serverError(http.statusCode, detail)
            }
            return try JSONDecoder().decode(HealthAPIResponse.self, from: data)
        } catch let error as APIError {
            throw error
        } catch {
            throw APIError.unreachable(error.localizedDescription)
        }
    }

    func predict(
        baseURLString: String,
        jpegData: Data,
        whiteBalance: Bool,
        testSet: TestSetMetadata?
    ) async throws -> PredictAPIResponse {
        let base = try normalizedBaseURL(baseURLString)
        let url = base.appendingPathComponent("predict")

        let boundary = "Boundary-\(UUID().uuidString)"
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("multipart/form-data; boundary=\(boundary)", forHTTPHeaderField: "Content-Type")

        var body = Data()
        func appendField(_ name: String, _ value: String) {
            body.append("--\(boundary)\r\n".data(using: .utf8)!)
            body.append("Content-Disposition: form-data; name=\"\(name)\"\r\n\r\n".data(using: .utf8)!)
            body.append("\(value)\r\n".data(using: .utf8)!)
        }

        appendField("white_balance", whiteBalance ? "true" : "false")
        if let ts = testSet {
            appendField("initials", ts.initials.trimmingCharacters(in: .whitespacesAndNewlines).uppercased())
            appendField("true_stage", ts.trueStage.shortStageLetter)
            appendField("banana_number", ts.bananaNumber.trimmingCharacters(in: .whitespacesAndNewlines))
            appendField("view", ts.viewNumber.trimmingCharacters(in: .whitespacesAndNewlines))
        }

        body.append("--\(boundary)\r\n".data(using: .utf8)!)
        body.append("Content-Disposition: form-data; name=\"file\"; filename=\"photo.jpg\"\r\n".data(using: .utf8)!)
        body.append("Content-Type: image/jpeg\r\n\r\n".data(using: .utf8)!)
        body.append(jpegData)
        body.append("\r\n--\(boundary)--\r\n".data(using: .utf8)!)

        request.httpBody = body

        do {
            let (data, response) = try await session.data(for: request)
            guard let http = response as? HTTPURLResponse else {
                throw APIError.invalidResponse
            }
            guard (200...299).contains(http.statusCode) else {
                let detail = (try? JSONDecoder().decode(ServerErrorDetail.self, from: data))?.detail ?? "HTTP \(http.statusCode)"
                throw APIError.serverError(http.statusCode, detail)
            }
            return try JSONDecoder().decode(PredictAPIResponse.self, from: data)
        } catch let error as APIError {
            throw error
        } catch {
            throw APIError.unreachable(error.localizedDescription)
        }
    }
}
